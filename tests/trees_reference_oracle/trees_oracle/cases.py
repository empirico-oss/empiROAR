"""The case table, the two dataset producers, and the checks that compare them.

Dataset A is the *reference* side: tskit writes the cohort as VCF and the
shipped `empiroar convert --from vcf` ingests it. Dataset B is the side under
test: `empiroar convert --from trees`. Nothing but the `.trees` file is shared,
so the two agree only if both are right about the tree sequence.

Both sides are produced by running the same binary the same way, so the
comparison crosses the interface a user crosses rather than putting one side
through the Python bindings and the other through a subprocess.

Two families, because the position policy admits no single comparison; see
:mod:`trees_oracle.fixtures` for what separates them and the README for why.
The collision-free family keys rows on `(chrom, pos, ref, alt)`; the
collision-heavy family, where the two sides' positions genuinely differ, keys
them on site order.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

from empiroar_oracle.tools import CheckResult, Status, failed, ok, require_success, run

from . import fixtures, roar


class Family(Enum):
    """Which comparison a case's fixture admits.

    Not a cosmetic grouping: the two differ in what they may assume about
    positions, and the wrong one on a case is a comparison that passes without
    lining the rows up. Each family's row check therefore re-derives the
    property it depends on from the fixture and fails if it does not hold.
    """

    COLLISION_FREE = "collision-free"
    COLLISION_HEAVY = "collision-heavy"


@dataclass(frozen=True)
class Case:
    """One fixture and the family whose comparison its positions admit.

    No tolerance field, and deliberately none: every case compares its rows
    exactly. The trees reader calls an isolated sample missing, as tskit does. A
    hom-ref call there was a bug, not a semantic gap, so nothing tolerates it.
    """

    name: str
    description: str
    family: Family = Family.COLLISION_FREE


CASES: list[Case] = [
    Case("biallelic_snv", "a plain coalescent cohort of single-ALT sites"),
    Case("singleton", "a wide cohort whose spectrum includes allele count 1"),
    Case("multiallelic", "sites with two and three ALTs, split into one row each"),
    Case("nested_mutations", "a mutation on a branch below another at the same site"),
    Case(
        "reverting_mutations",
        "mutations back to the ancestral state, which name no ALT and take their "
        "carriers off the row they revert",
    ),
    Case(
        "missing_heavy",
        "an individual with no ancestry, which both sides must call missing everywhere",
    ),
    Case(
        "dense_collisions",
        "more sites than base pairs, so the bump rule fires repeatedly",
        family=Family.COLLISION_HEAVY,
    ),
    Case(
        "collision_multiallelic",
        "colliding sites, one of them with three ALTs",
        family=Family.COLLISION_HEAVY,
    ),
]


def build_vcf_dataset(
    empiroar: str, vcf: str, dataset: str, workdir: str
) -> str | None:
    """Dataset A: the shipped VCF ingest. Returns an error string on failure."""
    done = run(
        [
            empiroar,
            "convert",
            "--from",
            "vcf",
            "--vcf",
            vcf,
            "--output",
            dataset,
            "--working-dir",
            os.path.join(workdir, "vcf-convert-work"),
            "--optimize-layout",
            "false",
        ]
    )
    return require_success(done, "empiroar convert --from vcf")


def build_trees_dataset(
    empiroar: str, trees: str, dataset: str, workdir: str
) -> str | None:
    """Dataset B: the trees reader, through the CLI. Returns an error on failure.

    The flags are the same ones dataset A is built with, minus the input
    spelling. `--trees-chroms` and `--trees-allele-labelling` are deliberately
    left off so the run takes the defaults -- one chromosome named `chr1`, and
    `RequireNucleotide`, which refuses a state that is not `A`/`C`/`G`/`T`
    rather than rewriting it. `fixtures.CHROM` restates the first, and
    `assert_sites_are_comparable` refuses such a fixture before it is written,
    so the second default is enforced on both sides rather than assumed on one.

    A binary built without `empiroar-convert`'s `trees` feature parses
    `--from trees` and then refuses it by name; that refusal arrives here as an
    ordinary failure with the rebuild instruction in it.
    """
    done = run(
        [
            empiroar,
            "convert",
            "--from",
            "trees",
            "--trees",
            trees,
            "--output",
            dataset,
            "--working-dir",
            os.path.join(workdir, "trees-convert-work"),
            "--optimize-layout",
            "false",
        ]
    )
    return require_success(done, "empiroar convert --from trees")


def check_dataset_coding(
    vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """The claims in `metadata.json` that the comparison is only valid under.

    `roar.alt_coded` inverts the minor-allele encoding, which is the wrong
    transform on a dataset that was not minor-encoded, and no path here supplies
    a reference FASTA so neither side may claim reference-anchored labels. Both
    are asserted rather than assumed, so a change in either write path is
    reported here instead of showing up as an unexplained genotype mismatch.
    """
    name = "dataset coding claims"
    for label, dataset in (("trees", trees_side), ("vcf", vcf_side)):
        if not dataset.minor_allele_encoded:
            return failed(
                name,
                f"the {label} dataset is not minor-allele encoded, so undoing that encoding "
                "is the wrong normalisation",
            )
        if dataset.reference_used:
            return failed(
                name,
                f"the {label} dataset claims reference-anchored labels, but this oracle "
                "supplies no reference FASTA",
            )
        if dataset.declared_variant_count != len(dataset.variants):
            return failed(
                name,
                f"the {label} dataset declares {dataset.declared_variant_count} variant(s) "
                f"but holds {len(dataset.variants)}",
            )
    if vcf_side.roar_format_version != trees_side.roar_format_version:
        return failed(
            name,
            f"trees wrote roar format {trees_side.roar_format_version}, vcf wrote "
            f"{vcf_side.roar_format_version}",
        )
    return ok(
        f"{name} (roar format {trees_side.roar_format_version}, minor-encoded, no reference)"
    )


def check_sample_identity(
    fixture: fixtures.Fixture, vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """Both datasets must name the same individuals in the same order.

    The expected list is computed from the tree sequence rather than taken from
    either dataset, so a path that reordered columns fails here instead of
    quietly relabelling everyone.
    """
    name = "sample ids and order"
    if trees_side.sample_ids != fixture.sample_ids:
        return failed(
            name,
            f"the trees dataset names {trees_side.sample_ids[:3]}…, but the tree sequence's "
            f"individual table implies {fixture.sample_ids[:3]}…",
        )
    if vcf_side.sample_ids != fixture.sample_ids:
        return failed(
            name,
            f"the VCF dataset names {vcf_side.sample_ids[:3]}…, expected "
            f"{fixture.sample_ids[:3]}…",
        )
    return ok(f"{name} ({len(fixture.sample_ids)} individuals)")


def check_variant_rows(
    fixture: fixtures.Fixture, vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """Same row count, and the same `(chrom, pos, ref, alt)` set on both sides.

    Keyed rather than positional. A multiallelic site's ALTs come out in
    different orders -- the trees reader sorts a site's derived states by their
    bytes so both reference passes agree, while the VCF path follows the ALT
    column -- so an ordered comparison would fail on a permutation that means
    nothing. Position order *between* sites is checked separately below.

    The expected set comes from `variant.alleles`, which never lists a derived
    state equal to the ancestral one, so this is also where a trees side that
    emitted a row for a reversion -- a REF equal to its own ALT -- would fail.
    """
    name = "variant rows"
    vcf_keys = {variant.key() for variant in vcf_side.variants}
    trees_keys = {variant.key() for variant in trees_side.variants}

    if len(vcf_side.variants) != len(vcf_keys) or len(trees_side.variants) != len(
        trees_keys
    ):
        return failed(name, "a dataset carries duplicate (chrom, pos, ref, alt) rows")
    if trees_keys != fixture.expected_keys:
        return failed(
            name,
            _key_difference(
                "trees dataset", trees_keys, "the site table", fixture.expected_keys
            ),
        )
    if vcf_keys != fixture.expected_keys:
        return failed(
            name,
            _key_difference(
                "VCF dataset", vcf_keys, "the site table", fixture.expected_keys
            ),
        )

    positions = [variant.position for variant in trees_side.variants]
    if positions != sorted(positions):
        return failed(
            name, "the trees dataset's rows are not in ascending position order"
        )
    if set(positions) != set(fixture.positions):
        return failed(
            name,
            f"the trees dataset covers {len(set(positions))} base pair(s); the fixture's "
            f"sites occupy {len(set(fixture.positions))}",
        )
    return ok(
        f"{name} ({len(trees_keys)} rows over {len(set(positions))} site(s), of which "
        f"{fixture.reverting_sites} carry a mutation back to the ancestral state)"
    )


def check_genotypes(
    fixture: fixtures.Fixture,
    vcf_side: roar.RoarDataset,
    trees_side: roar.RoarDataset,
) -> CheckResult:
    """Per-variant bitmaps, compared exactly in a canonical ALT-coded form.

    Both ingest paths run `MinorEncodingSource`, so `encoded_homs` holds the
    *minor* homozygotes and `encoded_allele_flip` says which. `roar.alt_coded`
    undoes that on both sides; the flip flags themselves are compared by
    :func:`check_storage_orientation`, so the normalisation cannot hide a
    disagreement about the encoding.

    No tolerance of any kind, in any family. Missing calls are part of the
    comparison, which is what makes the `missing_heavy` case a check on
    `isolated_as_missing` rather than a record of a divergence;
    :func:`check_isolated_calls` then pins both sides against tskit's own answer,
    because two readers can agree and both be wrong.
    """
    name = "genotype bitmaps"
    sample_count = len(fixture.sample_ids)
    ours = trees_side.by_key()
    theirs = vcf_side.by_key()

    for key in sorted(set(ours) & set(theirs)):
        problem = _compare_exact(
            str(key),
            roar.alt_coded(ours[key], sample_count),
            roar.alt_coded(theirs[key], sample_count),
        )
        if problem:
            return failed(name, problem)
    return ok(f"{name} ({len(ours)} row(s) x {sample_count} sample(s))")


def check_isolated_calls(
    fixture: fixtures.Fixture,
    vcf_side: roar.RoarDataset,
    trees_side: roar.RoarDataset,
) -> CheckResult:
    """Each side's `missings` must be the columns tskit itself calls isolated.

    This is what `Fixture.isolated_columns` earns its place now that no tolerance
    covers isolated samples. The genotype check already requires the two datasets to
    *agree* about `missings`, but two readers can agree and both be wrong: the
    expected set here comes from `variant.genotypes < 0`, which is tskit's answer
    under its default `isolated_as_missing=True`, so each side is judged against
    tskit rather than against the other. It runs in both families, because
    nothing about it depends on positions being comparable.

    Per site, not per fixture. An ancestry gap over part of the coordinate space
    isolates a sample at some sites and not others, and a unioned expectation
    would pass a reader that spread one site's missingness across the whole
    chromosome -- which is exactly what a per-tree resolution cached on the wrong
    key would do.
    """
    name = "isolated samples"
    for label, dataset in (("trees", trees_side), ("vcf", vcf_side)):
        rows_by_site = _rows_by_site(fixture, dataset)
        if isinstance(rows_by_site, str):
            return failed(name, f"{label} dataset: {rows_by_site}")
        for index, (site, rows) in enumerate(zip(fixture.sites, rows_by_site)):
            for row in rows:
                if row.missings != site.isolated_columns:
                    return failed(
                        name,
                        f"site {index} ({row.ref}>{row.alt} at bp {row.position}): the "
                        f"{label} dataset is missing at {sorted(row.missings)}, but tskit "
                        f"calls {sorted(site.isolated_columns)} isolated there",
                    )
    uncalled = sum(len(site.isolated_columns) for site in fixture.sites)
    return ok(
        f"{name} ({uncalled} uncalled call(s) over {len(fixture.sites)} site(s), from "
        "tskit's own genotypes)"
    )


def check_storage_orientation(
    vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """The minor-encoding decision must be the same on both sides.

    `encoded_allele_flip` is derived from the row's own allele counts by shared
    code, so two paths that produced the same genotypes must also have made the
    same flip. Comparing it separately is what keeps the canonicalisation in
    :func:`check_genotypes` from being able to hide an encoding difference.
    """
    name = "storage orientation"
    ours = trees_side.by_key()
    theirs = vcf_side.by_key()
    flipped = 0
    for key in sorted(set(ours) & set(theirs)):
        mine, yours = ours[key], theirs[key]
        if (mine.encoded_allele_is_alt, mine.encoded_allele_flip) != (
            yours.encoded_allele_is_alt,
            yours.encoded_allele_flip,
        ):
            return failed(
                name,
                f"{key}: trees is_alt={mine.encoded_allele_is_alt} flip={mine.encoded_allele_flip}, "
                f"vcf is_alt={yours.encoded_allele_is_alt} flip={yours.encoded_allele_flip}",
            )
        flipped += int(mine.encoded_allele_flip)
    return ok(f"{name} ({flipped} of {len(ours)} row(s) stored minor-flipped)")


def check_variant_ids(
    vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """`genetic_entity_id` must be the same `chrom:pos:ref:alt` string on both sides."""
    name = "variant ids"
    ours = trees_side.by_key()
    theirs = vcf_side.by_key()
    for key in sorted(set(ours) & set(theirs)):
        if ours[key].variant_id != theirs[key].variant_id:
            return failed(
                name,
                f"{key}: trees {ours[key].variant_id!r} vs vcf {theirs[key].variant_id!r}",
            )
    return ok(f"{name} ({len(ours)} row(s))")


def check_ordered_variant_rows(
    fixture: fixtures.Fixture,
    vcf_side: roar.RoarDataset,
    trees_side: roar.RoarDataset,
) -> CheckResult:
    """The two datasets' rows must line up 1:1 in site order, and the bump must hold.

    Positions are *not* compared: the whole point of the family is that the
    trees side's differ. What is compared instead is the pairing the two sides
    have to agree on -- each site's rows, in order, with a multiallelic site's
    ALTs sorted so the two paths' orderings of one site are not mistaken for a
    disagreement -- plus the contract the bump rule itself states: the emitted
    base pairs are strictly increasing, so no two sites ended up on one bp and
    none was dragged behind its predecessor.

    The VCF side is only required to be non-decreasing, because it is where the
    collisions are visible: several sites share a POS there.
    """
    name = "variant rows"
    if not fixture.colliding_sites:
        return failed(
            name,
            f"none of the fixture's {len(fixture.sites)} site(s) share a rounded base pair, so "
            "the bump rule never fires and this case is a duplicate of the collision-free "
            "family rather than the thing it claims to test",
        )

    trees_rows = _rows_by_site(fixture, trees_side)
    if isinstance(trees_rows, str):
        return failed(name, f"trees dataset: {trees_rows}")
    vcf_rows = _rows_by_site(fixture, vcf_side)
    if isinstance(vcf_rows, str):
        return failed(name, f"VCF dataset: {vcf_rows}")

    # The VCF side's contig id is the one this package writes into the header;
    # the trees side's comes from the CLI's default chromosome layout. Nothing
    # else in this family compares the two datasets' chromosomes, because the
    # pairing is by order rather than by key.
    for label, dataset in (("trees", trees_side), ("VCF", vcf_side)):
        chroms = {variant.chrom for variant in dataset.variants}
        if chroms != {fixtures.CHROM}:
            return failed(
                name,
                f"the {label} dataset holds chromosome(s) {sorted(chroms)}, but the fixture "
                f"is one cohort on {fixtures.CHROM}",
            )

    for index, site in enumerate(fixture.sites):
        for label, rows in (("trees", trees_rows[index]), ("VCF", vcf_rows[index])):
            alleles = tuple((row.ref, row.alt) for row in rows)
            if alleles != site.alleles:
                return failed(
                    name,
                    f"site {index} (coordinate rounding to bp {site.rounded_position}): the "
                    f"{label} dataset holds {list(alleles)}, but the site table implies "
                    f"{list(site.alleles)}",
                )

    trees_positions = _site_positions("trees", trees_rows)
    if isinstance(trees_positions, str):
        return failed(name, trees_positions)
    vcf_positions = _site_positions("VCF", vcf_rows)
    if isinstance(vcf_positions, str):
        return failed(name, vcf_positions)

    for index, (earlier, later) in enumerate(zip(trees_positions, trees_positions[1:])):
        if later <= earlier:
            return failed(
                name,
                f"sites {index} and {index + 1} both landed at or before bp {earlier} on the "
                "trees side; the bump rule must give every site its own base pair, which is "
                "what the row ordering and the reference layout both rest on",
            )
    if vcf_positions != sorted(vcf_positions):
        return failed(
            name, "the VCF dataset's sites are not in ascending position order"
        )

    return ok(
        f"{name} ({fixture.row_count} rows over {len(fixture.sites)} site(s), of which "
        f"{fixture.colliding_sites} round onto a bp an earlier site took; the trees side "
        f"spreads them over {trees_positions[-1] - trees_positions[0] + 1} bp, the VCF side "
        f"over {vcf_positions[-1] - vcf_positions[0] + 1})"
    )


def check_ordered_storage_orientation(
    fixture: fixtures.Fixture, vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """`encoded_allele_is_alt` and `encoded_allele_flip`, row for paired row."""
    name = "storage orientation"
    flipped = 0
    for row, mine, yours in _paired_rows(fixture, vcf_side, trees_side):
        if (mine.encoded_allele_is_alt, mine.encoded_allele_flip) != (
            yours.encoded_allele_is_alt,
            yours.encoded_allele_flip,
        ):
            return failed(
                name,
                f"{row}: trees is_alt={mine.encoded_allele_is_alt} flip={mine.encoded_allele_flip}, "
                f"vcf is_alt={yours.encoded_allele_is_alt} flip={yours.encoded_allele_flip}",
            )
        flipped += int(mine.encoded_allele_flip)
    return ok(f"{name} ({flipped} of {fixture.row_count} row(s) stored minor-flipped)")


def check_ordered_genotypes(
    fixture: fixtures.Fixture, vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """Bitmaps, ALT-coded, compared exactly for every paired row.

    Missing calls included, on the same terms as the collision-free family's:
    there is nothing either reader may disagree about here.
    """
    name = "genotype bitmaps"
    sample_count = len(fixture.sample_ids)
    for row, mine, yours in _paired_rows(fixture, vcf_side, trees_side):
        problem = _compare_exact(
            row,
            roar.alt_coded(mine, sample_count),
            roar.alt_coded(yours, sample_count),
        )
        if problem:
            return failed(name, problem)
    return ok(f"{name} ({fixture.row_count} row(s) x {sample_count} sample(s))")


def check_self_described_variant_ids(
    vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> CheckResult:
    """Each row's `genetic_entity_id` must describe the row it sits on.

    The collision-free family compares the two sides' ids to each other; here
    they legitimately differ, because the positions in them do. What still has
    to hold -- and what a bumped position could plausibly break, by leaving the
    id built from the pre-bump coordinate -- is that each side's id agrees with
    its own `chrom`, `pos`, `ref` and `alt` columns.
    """
    name = "variant ids"
    rows = 0
    for label, dataset in (("trees", trees_side), ("vcf", vcf_side)):
        for variant in dataset.variants:
            expected = ":".join(
                (variant.chrom, str(variant.position), variant.ref, variant.alt)
            )
            if variant.variant_id != expected:
                return failed(
                    name,
                    f"the {label} dataset holds id {variant.variant_id!r} on a row at "
                    f"{expected}",
                )
            rows += 1
    return ok(f"{name} ({rows} row(s) across both datasets)")


def _site_positions(
    label: str, rows_by_site: list[list[roar.RoarVariant]]
) -> list[int] | str:
    """One base pair per site, or why a site does not have one.

    A multiallelic site occupies several rows and they all belong to the same
    base pair, which is why the bump rule's strict increase is a statement about
    sites rather than about rows.
    """
    positions: list[int] = []
    for index, group in enumerate(rows_by_site):
        occupied = {variant.position for variant in group}
        if len(occupied) != 1:
            return (
                f"site {index} occupies base pairs {sorted(occupied)} in the {label} dataset; "
                "a site's ALTs are one site's rows and share its position"
            )
        positions.append(occupied.pop())
    return positions


def _rows_by_site(
    fixture: fixtures.Fixture, dataset: roar.RoarDataset
) -> list[list[roar.RoarVariant]] | str:
    """A dataset's rows cut into one group per site, or why they could not be.

    Both writers emit a site's rows together and sites in site order, so the cut
    is the fixture's per-site row counts applied to the stored order. A site's
    group is sorted by `(ref, alt)`: the trees reader orders a site's ALTs by
    their derived-state bytes and the VCF path follows the ALT column, and that
    permutation is not a disagreement.
    """
    if len(dataset.variants) != fixture.row_count:
        return (
            f"holds {len(dataset.variants)} row(s); the site table implies "
            f"{fixture.row_count}"
        )
    groups: list[list[roar.RoarVariant]] = []
    cursor = 0
    for site in fixture.sites:
        group = dataset.variants[cursor : cursor + len(site.alleles)]
        groups.append(sorted(group, key=lambda variant: (variant.ref, variant.alt)))
        cursor += len(site.alleles)
    return groups


def _paired_rows(
    fixture: fixtures.Fixture, vcf_side: roar.RoarDataset, trees_side: roar.RoarDataset
) -> list[tuple[str, roar.RoarVariant, roar.RoarVariant]]:
    """`(label, trees row, vcf row)` for every row, paired by site order.

    Only called after :func:`check_ordered_variant_rows` has established that
    both sides cut into the site table's groups, which is why the cut is not
    re-checked here.
    """
    trees_rows = _rows_by_site(fixture, trees_side)
    vcf_rows = _rows_by_site(fixture, vcf_side)
    if isinstance(trees_rows, str) or isinstance(vcf_rows, str):
        raise ValueError("the datasets no longer cut into the site table's groups")
    return [
        (
            f"site {index} ({mine.ref}>{mine.alt}, trees bp {mine.position}, "
            f"vcf bp {yours.position})",
            mine,
            yours,
        )
        for index in range(len(fixture.sites))
        for mine, yours in zip(trees_rows[index], vcf_rows[index])
    ]


def _compare_exact(
    row: str, mine: roar.AltCodedCalls, yours: roar.AltCodedCalls
) -> str | None:
    """`row` names the row in whichever way its family lines rows up."""
    for label, left, right in (
        ("hets", mine.hets, yours.hets),
        ("encoded_homs", mine.encoded_homs, yours.encoded_homs),
        ("missings", mine.missings, yours.missings),
    ):
        if left != right:
            return (
                f"{row} {label}: trees {sorted(left)} vs vcf {sorted(right)} "
                f"(only in trees {sorted(left - right)}, only in vcf {sorted(right - left)})"
            )
    return None


def _key_difference(
    left_name: str,
    left: set[roar.VariantKey],
    right_name: str,
    right: set[roar.VariantKey],
) -> str:
    only_left = sorted(left - right)[:3]
    only_right = sorted(right - left)[:3]
    return (
        f"{left_name} has {len(left)} row(s), {right_name} implies {len(right)}; "
        f"only in {left_name}: {only_left}; only in {right_name}: {only_right}"
    )


def run_case(case: Case, empiroar: str, workdir: str) -> list[CheckResult]:
    """Build the fixture, produce both datasets, and compare them."""
    os.makedirs(workdir, exist_ok=True)
    try:
        fixture = fixtures.build(case.name, workdir)
    except AssertionError as error:
        return [failed("fixture", str(error))]

    vcf = os.path.join(workdir, f"{case.name}.vcf")
    fixtures.write_vcf(fixture.trees_path, vcf, fixture.sample_ids)

    vcf_dataset = os.path.join(workdir, "from_vcf.roar")
    problem = build_vcf_dataset(empiroar, vcf, vcf_dataset, workdir)
    if problem:
        return [failed("vcf ingest", problem)]

    trees_dataset = os.path.join(workdir, "from_trees.roar")
    problem = build_trees_dataset(empiroar, fixture.trees_path, trees_dataset, workdir)
    if problem:
        return [failed("trees ingest", problem)]

    try:
        vcf_side = roar.read_dataset(vcf_dataset)
        trees_side = roar.read_dataset(trees_dataset)
    except (OSError, ValueError) as error:
        return [failed("read datasets", str(error))]

    results = [
        CheckResult("both datasets produced", Status.OK, ""),
        check_dataset_coding(vcf_side, trees_side),
        check_sample_identity(fixture, vcf_side, trees_side),
    ]
    if any(result.status is Status.FAIL for result in results):
        return results
    return results + _COMPARISONS[case.family](fixture, vcf_side, trees_side)


def compare_by_position(
    fixture: fixtures.Fixture,
    vcf_side: roar.RoarDataset,
    trees_side: roar.RoarDataset,
) -> list[CheckResult]:
    """The collision-free family's comparison, keyed on `(chrom, pos, ref, alt)`."""
    rows = check_variant_rows(fixture, vcf_side, trees_side)
    if rows.status is Status.FAIL:
        return [rows]
    return [
        rows,
        check_variant_ids(vcf_side, trees_side),
        check_storage_orientation(vcf_side, trees_side),
        check_genotypes(fixture, vcf_side, trees_side),
        check_isolated_calls(fixture, vcf_side, trees_side),
    ]


def compare_by_site_order(
    fixture: fixtures.Fixture,
    vcf_side: roar.RoarDataset,
    trees_side: roar.RoarDataset,
) -> list[CheckResult]:
    """The collision-heavy family's comparison, keyed on site order.

    Neither family reads the `Case`: there is nothing left for a case to declare
    now that no comparison carries a tolerance, and the guard that keeps a
    non-colliding fixture out of this family is the fixture's own collision count.

    The row check runs alone first because everything after it pairs rows the
    way it has just proved they pair; running them on datasets that did not cut
    into the site table's groups would report the same disagreement four times
    in less legible ways.
    """
    rows = check_ordered_variant_rows(fixture, vcf_side, trees_side)
    if rows.status is Status.FAIL:
        return [rows]
    return [
        rows,
        check_self_described_variant_ids(vcf_side, trees_side),
        check_ordered_storage_orientation(fixture, vcf_side, trees_side),
        check_ordered_genotypes(fixture, vcf_side, trees_side),
        check_isolated_calls(fixture, vcf_side, trees_side),
    ]


_COMPARISONS = {
    Family.COLLISION_FREE: compare_by_position,
    Family.COLLISION_HEAVY: compare_by_site_order,
}
