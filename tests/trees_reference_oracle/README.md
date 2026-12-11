# Trees reference oracle

Checks that empiroar's msprime/tskit `.trees` reader agrees with an
implementation empiroar did not write.

## What this is for, and what it is not

`cargo test -p empiroar-simulation` already carries an oracle
(`tests/genotype_oracle.rs`) that computes every genotype a second time: the
implementation walks *down* from a mutation's node across tskit's sample lists,
the oracle walks *up* from each sample across the parent array. That catches a
coding mistake in either walk, and it is the check that runs on every PR.

What it cannot catch is a **shared misunderstanding of the format**. Both walks
are ours, both read the same tskit handle, and both encode the same beliefs
about what a mutation means. If those beliefs are wrong the two agree perfectly
and the suite stays green. Every other genotype format in this repository has an
external oracle for exactly that reason — `plink_reference_oracle`,
`vcf_reference_oracle`, `bgen_reference_oracle`, `pgen_reference_oracle` — and
trees had none.

This harness crosses a genuinely independent implementation:

```text
.trees fixture ──> tskit ts.write_vcf() ──> empiroar convert --from vcf ───> dataset A
               └──> empiroar convert --from trees ─────────────────────────> dataset B
assert A == B
```

tskit's VCF writer is written by the tskit authors from tskit's own genotype
semantics, and empiroar's VCF reader is a noodles-based parser that shares no
code with the trees path. Dataset A therefore encodes tskit's opinion of the
tree sequence; dataset B encodes empiroar's. They agree only if both are right.

Both sides are produced by running the same binary the same way, with the same
flags but a different `--from`. That is deliberate: the comparison crosses the
interface a user crosses, rather than putting one side through the Python
bindings and the other through a subprocess and leaving the difference between
those two surfaces inside the result.

## Prerequisites

| Dependency | Used for | If missing |
|---|---|---|
| `msprime`, `tskit` | building the fixtures and writing the reference VCF | the whole run reports `SKIPPED` |
| `pyarrow` | reading the ROAR parquet back | the whole run reports `SKIPPED` |
| an `empiroar` binary with the `trees` feature | both `convert` directions | built by the run itself |

msprime is GPLv3 and is **not** in the workspace lock or the `simulation` extra.
A skip on a default `uv sync` is expected. Install it in the process that runs
this harness (`pip install msprime`), never via `uv add`. The skip is **printed
and counted**, and a run where nothing was compared exits non-zero unless
`--allow-all-skipped` is passed: a silent all-skip is indistinguishable from a
pass.

### The `trees` feature, and why this oracle builds its own binary

`--from trees` is behind `empiroar-convert`'s `trees` feature, which is off by
default so that the shipped CLI, image and wheels carry neither tskit nor the C
toolchain its build needs. The clap *value* is not gated, so a binary built
without the feature parses `--from trees` and then refuses the run by name.

The shared `build_empiroar` in `tests/oracle_harness` does not pass the feature,
and every oracle writes into the same `target/debug/empiroar`, so this one runs
its own `cargo build -p empiroar-cli --bin empiroar --features trees` rather
than adding a parameter to a helper four other oracles call. A binary supplied
with `--empiroar` must carry the feature; if it does not, every case fails at
`trees ingest` with the rebuild instruction the CLI itself prints.

The structural difference from the other oracles in this directory is that the
reference implementation is tskit's VCF writer (a Python library) rather than a
third-party program on `PATH`. The only empiroar binary involved is one this
harness builds. msprime is a job-local fixture generator, not a locked
dependency.

## Run

msprime is not in `uv.lock` (see above), so a fresh checkout has to install it
into the environment the harness runs in before the first line does anything but
skip:

```bash
uv pip install msprime
uv run --no-project python tests/trees_reference_oracle/run_oracle.py
```

This oracle does not run in CI, like the other reference oracles.
Run it when changing `crates/empiroar-trees` or the trees convert path. The
in-crate oracle (`tests/genotype_oracle.rs`) is still the check that runs on every
PR.

Useful flags:

- `--workdir DIR` keep the workspace instead of a temporary directory
- `--empiroar PATH` use an existing binary, which must carry the `trees` feature
- `--case NAME` run one case
- `--allow-all-skipped` exit zero when the reference implementation is absent

## Cases

Two families, because the position policy admits no single comparison; the next
section is what separates them.

**Collision-free**, compared by `(chrom, pos, ref, alt)`:

| Case | What it exercises |
|---|---|
| `biallelic_snv` | a plain coalescent cohort, one ALT per site |
| `singleton` | a 24-individual cohort whose spectrum includes allele count 1 |
| `multiallelic` | hand-placed sites with two and three ALTs, which both paths split into one ROAR row per ALT |
| `nested_mutations` | a mutation on a branch *below* another mutation at the same site |
| `reverting_mutations` | a JC69 cohort mutated hard enough that some lineages mutate *back* to the ancestral state, which names no ALT |
| `missing_heavy` | an individual with no ancestry at all, which tskit calls isolated and writes as `.|.`, and which both paths must store as a missing call |

**Collision-heavy**, compared by site order:

| Case | What it exercises |
|---|---|
| `dense_collisions` | 421 infinite-sites mutations over 380 addressable base pairs, 174 of which round onto a bp an earlier site took |
| `collision_multiallelic` | four hand-placed fractional sites, two of them colliding, one carrying three ALTs |

`multiallelic` and `nested_mutations` are hand-placed onto a simulated tree
rather than simulated: a coalescent run produces those shapes only at rates that
make the fixture large and the case dependent on a seed, and the nesting
relation is the entire point of the second one. `nested_mutations` matters
because a reader that unions each mutation's subtree — the obvious
implementation — inflates the outer ALT's carriers with the haplotypes the inner
mutation overwrote, and the resulting row is still biallelic with a plausible
allele count. Nothing downstream notices.

`reverting_mutations` is deliberately *not* hand-placed. Reversions are what an
ordinary JC69 run produces by itself once `discrete_genome=True` lets two
mutations share an integer coordinate, and at the human mutation rate over a
whole genome there are on the order of half a million of them — so what the case
has to show is that the everyday regime reaches the shape, not that the shape can
be constructed. The rate is an order of magnitude above `biallelic_snv`'s so one
small fixture gets there; `fixtures._reverting_mutations` then asserts the built
fixture really carries one, and the reverting site count is printed on every
case's `variant rows` line so a fixture that merely reverts *less* is visible
rather than silent. See "Reversions" below for what the two sides have to agree
about.

## The position policy, and the two families it forces

tskit site positions are `f64`. empiroar's trees reader projects them to `u32`
base pairs with `round`, and **when two sites round to the same bp it bumps the
later one to the next free bp** (`crates/empiroar-trees/src/plan/positions.rs`).
That rule is order-dependent by construction: the bp a site gets depends on what
was emitted before it.

`tskit.TreeSequence.write_vcf` takes a `position_transform` callable, but it is
a pure function over the position array and cannot express an order-dependent
bump. There is therefore no single comparison that covers both a fixture whose
positions are directly comparable and one whose positions are not, and a fixture
belongs to exactly one family.

### Collision-free: positions are the key

`msprime.sim_mutations(..., discrete_genome=True)` places every mutation on an
integer coordinate and collapses repeated draws onto one site, so no two sites
share a rounded bp, the bump never fires, and both paths put a site on the same
base pair. "For free" is not "verified", so
`fixtures.assert_positions_are_injective` recomputes the projection over every
fixture in this family before it is written and raises if two sites share a
rounded bp.

### Collision-heavy: the bump rule is the thing under test

`discrete_genome=False` is infinite-sites: every mutation gets its own `f64`
coordinate, so a fixture with more sites than base pairs has many rounding onto
a bp an earlier site already holds. This is the regime `positions.rs` describes
as the normal case at production scale — "tens of millions of sites over a
coordinate space of comparable size" — and the rule matters there because both
passes of the reference workflow must land every site on the same bp: the FASTA
base written for a site is only the right REF if the ingest pass agrees where
that site is.

The two sides' position columns genuinely differ here and cannot be reconciled,
so the comparison is keyed on **site order** instead:

- each dataset's rows are cut into one group per site, using the row counts the
  site table implies, and the groups are paired 1:1 in ascending order — both
  writers emit a site's rows together and sites in site order, which is why the
  cut is a slice of the stored order rather than a sort;
- REF, ALT and the genotype bitmaps must match position-for-position in that
  pairing, with a multiallelic site's rows sorted by `(ref, alt)` on both sides
  so the two paths' orderings of one site are not mistaken for a disagreement;
- the trees side's **site** positions must be strictly increasing, which is the
  bump rule's actual contract. Not its *row* positions: a multiallelic site
  occupies several rows and they share its base pair, so the check reduces each
  site's group to one bp first;
- the VCF side's positions need only be non-decreasing, because that is where
  the collisions are still visible — several sites share a POS there.

A fixture that stopped colliding would pass every one of those checks while
exercising none of the rule, so `fixtures.assert_positions_collide` refuses one
at build time and `check_ordered_variant_rows` refuses one again at compare
time, from the fixture's own collision count. The counts are reported per case,
so a fixture that merely collides *less* is visible rather than silent.

### What both families are checked for

`fixtures.assert_sites_are_comparable` runs over every fixture regardless of
family and raises on:

- a site rounding below bp 1 (the trees reader clamps to 1, `write_vcf` refuses
  outright),
- a site implying no ROAR row — one carrying no mutation, or one whose every
  mutation reverts to the ancestral state (see "Reversions"),
- an allele state that is not a single nucleotide (see below).

## Position offsets

VCF is 1-based and tskit positions are 0-based, so the obvious worry is an
off-by-one. It was settled by running the writer rather than by reading the
documentation: tskit writes the transformed coordinate into `POS` **verbatim**
and adds no offset of its own, which is why `write_vcf` has an
`allow_position_zero` parameter at all — a site at coordinate 0 would otherwise
produce an illegal `POS 0`. `assert_sites_are_comparable` rejects any fixture
with a site below bp 1, so that parameter never has to be relaxed.

At the collision-heavy family's site density a coordinate below 0.5 is
near-certain rather than a remote edge case, so those fixtures are simulated
under a `RateMap` whose mutation rate is zero over the first stretch of the
coordinate space. Excluding the region is deterministic; picking a seed that
happens to miss it is not.

## Allele states

A binary mutation model — `msprime.BinaryMutationModel`, and the legacy
`msprime.mutate`'s default — produces the states `"0"` and `"1"`. Such a site has
no reference base, so neither side can label it honestly:
`AlleleLabelling::RelabelNonNucleotide` would rewrite it onto `A`/`C`/`G`/`T`
while `write_vcf` emitted `0` and `1` verbatim, and the two sides would disagree
about REF and ALT for a reason that has nothing to do with genotypes.

Fixtures therefore name `msprime.JC69()`, which produces nucleotide states
directly — named rather than left to `sim_mutations`' own default, which is the
same model, because it is an invariant here rather than a convenience. The
assumption is enforced rather than documented: `assert_sites_are_comparable`
refuses a fixture carrying a state outside `A`/`C`/`G`/`T`.

The ingest agrees rather than relying on that check alone. empiroar's default
policy is `AlleleLabelling::RequireNucleotide`, which refuses such a state rather
than relabelling it, and no case here passes the opt-in
`--trees-allele-labelling relabel-non-nucleotide`. The fixture check is still
worth keeping: it fails while the fixture is being *built*, naming the mutation
model that produced the offending state, rather than surfacing as an ingest
failure a layer down.

## Reversions

A mutation whose derived state equals its site's ancestral state is a
**reversion**: it returns a lineage to the REF rather than naming a new allele.
tskit's position is unambiguous and is what both sides must reproduce — it reuses
allele index 0 for such a state, so `variant.alleles` never lists it, the site
stays biallelic, and `write_vcf` calls every haplotype below the reversion `0`.

empiroar's trees reader now agrees. It plans no row for a reversion (a row whose
REF equals its ALT is not a variant) while leaving the mutation in the table,
where the decode's last-write-wins rule resolves the haplotypes it covers to the
ancestral state and so takes them *off* the row of the mutation it undid. No
subtraction step is involved: a haplotype's final state is resolved before
anything is counted, which is the same mechanism `nested_mutations` exercises for
a mutation to a *third* state.

`plan::alleles::split_site` must not refuse a reverting site: refusing one
would fail the entire ingest on the first one, and reversions are not rare: at msprime's own `sim_mutations` defaults over 500 diploids and 1 Mb,
the human rate of 1e-8 already produces one, and the stack's target shape implies
hundreds of thousands genome-wide.

Two checks cover it, both already in the table below. `variant rows` derives its
expected set from `variant.alleles`, so a trees side that emitted a row for a
reversion would have a key the site table does not imply; `genotype bitmaps`
compares the reverted haplotypes' individuals against a VCF side that read
tskit's own `0`, so a trees side that left them on the reverted row would differ
there.

**The one shape this oracle cannot cover** is a site that reverts *in full* —
whose only mutations are reversions. The trees reader is right to drop it (every
haplotype ends on the ancestral state, so nothing segregates), but tskit writes
it as a legal, monomorphic `ALT=.` record and `convert --from vcf` refuses one
outright: "ALT is empty, so there is no alternate allele to store". The reference
side of the comparison therefore cannot be built at all, so
`assert_sites_are_comparable` refuses such a fixture at build time and names why.
The zero-row site is covered instead by `crates/empiroar-trees`'s own
`reverting_mutation_cohort`, which has no VCF in the loop.

The other two `--trees-*` knobs the harness leaves at their defaults —
`--trees-chroms` and the alt-major pair — are defaults on purpose and not
absences: a layout or policy value must *match* the reference report a separate
pass wrote, the plan fingerprint is what enforces that, and no case here supplies
a reference at all.

## What is compared, and the one normalisation

Per case, whichever family it is in:

| Check | What it proves |
|---|---|
| `dataset coding claims` | both `metadata.json` files declare minor-allele encoding and no reference, which are the preconditions the normalisation below is only valid under |
| `sample ids and order` | both datasets name the same individuals in the same order, against a list derived from the tree sequence's individual table rather than from either dataset |

Then the family's own five, which differ in how they line the rows up:

| Check | Collision-free | Collision-heavy |
|---|---|---|
| `variant rows` | the `(chrom, pos, ref, alt)` sets match each other *and* the rows tskit's own `variant.alleles` implies — which is also what refuses a row invented for a reversion — with no duplicates and ascending positions | each side cuts into the site table's groups with the same REF and ALT per site, the trees side's site positions strictly increase, and the fixture actually collides |
| `variant ids` | `genetic_entity_id` is the same `chrom:pos:ref:alt` string on both sides | each side's `genetic_entity_id` describes the row it sits on, which the two sides' positions do not allow to be the same string |
| `storage orientation` | `encoded_allele_is_alt` and `encoded_allele_flip` agree row for row | the same, over rows paired by site order |
| `genotype bitmaps` | the het, alternate-hom and missing sets agree sample for sample | the same, over rows paired by site order |
| `isolated samples` | each side's missing set equals the columns tskit itself calls isolated *at that site*, read from `variant.genotypes < 0` | identical; nothing about this check depends on positions being comparable |

No comparison in either family carries a tolerance. `genotype bitmaps` compares
all three bitmaps exactly; `isolated samples` is the one check that judges each
side against tskit rather than against the other, because two readers can agree
about a missing set and both be wrong.

ROAR is read directly from the parquet rather than through a CLI export. Both
sides are ROAR, so an export would put the *same* writer in front of both and
any disagreement it flattened would go unseen. `trees_oracle/roar.py` therefore
decodes the stored roaring bitmaps itself, written from the Roaring portable
serialization specification rather than ported from the Rust, so a
misunderstanding of the container framing does not cancel out.

Rows come back in **stored order**, not sorted. The collision-heavy family pairs
the two datasets by site order, and a sort keyed on position would scramble the
rows of sites that share one; sorting would also make the collision-free
family's ascending-position check an assertion about the reader in `roar.py`
rather than about what the writers emitted.

### The normalisation: minor-allele encoding (applies to every case)

Both ingest paths run `MinorEncodingSource`
(`crates/empiroar-convert/src/convert/minor_encoding.rs`), which stores the
**minor** homozygotes in `encoded_homs` and records the decision in
`encoded_allele_flip`. On a flipped row the bitmap therefore holds hom-*REF*
samples, and the hom-ALT set is the complement of the three stored bitmaps over
the cohort.

`roar.alt_coded` undoes that on both sides, mirroring
`alt_coded_view_for_tier_a`, so the comparison is in one canonical ALT-coded
form.

This is legitimate rather than a papering-over, and it is bounded two ways.
First, `encoded_allele_flip` is not tolerated as a difference: `storage
orientation` compares the flags themselves row for row, and fails if the two
paths made different encoding decisions. The canonicalisation therefore cannot
hide an encoding disagreement — it only removes it as a *reason* for the
genotype check to report a mismatch it has already reported more precisely.
Second, `alt_coded` refuses outright to normalise a row with
`encoded_allele_is_alt = false`: no path in this oracle supplies a reference
FASTA, so no row should be reference-swapped, and one that was would fail rather
than be quietly corrected.

In practice the two paths agree on the flip on every row of every case — the
flag is derived from the row's own allele counts by shared code — so the
normalisation is currently a no-op that is nevertheless load-bearing if either
path's orientation ever changes.

## Isolated samples: what `missing_heavy` proves

An individual with no ancestry is *isolated* in tskit's terms, and tskit's
position is that such a sample's genotype is unknown: `variant.genotypes`
returns `-1` and `write_vcf(isolated_as_missing=True)` — the default — emits
`.|.`. empiroar's VCF reader stores that as a missing call.

**The trees reader agrees, and this case is what proves it.** Both sides carry
the same missing set, both are checked against tskit's own per-site answer, and
nothing here is tolerated. `missing_heavy` is an ordinary case compared exactly
like every other one.

Isolated samples need care here. A sample below no mutation falls out of the carrier walk as a non-carrier, so it would be stored hom-ref unless the reader records it as missing. Hom-ref is a *fabricated* genotype: hom-ref is a claim about inheritance, and an individual with no ancestry has none to make it from. The comparison is therefore exact, with no tolerance.

What the reader does, and what this case exercises:

- an individual **either** of whose haplotypes is isolated over the tree covering
  a site is stored as a missing call at that site. There is no half-missing
  state in ROAR's three bitmaps, which are indexed by individual, so half an
  unknown genotype is an unknown genotype — the same rule `empiroar-vcf` applies
  to a `./1`, and the same one tskit's writer applies when it emits `.|.`;
- the missing column is *removed* from the het and alternate-hom bitmaps, not
  merely added to the missing one, so the three stay pairwise disjoint;
- it is unconditional. There is no policy flag, because tskit's default is
  missing and a second code path would be a second thing to get wrong.

Two things this deliberately does **not** affect. `add_missingness`
(`empiroar-simulation`) still *simulates* the absence of data by masking calls
over an already-written dataset; that is a different operation from reading an
ancestry gap out of the input, and the crate still refuses to conflate them. And
the behaviour is not limited to hand-built fixtures: a `.trees` file produced by
`keep_intervals`, `delete_intervals` or any pipeline that leaves ancestry gaps
carries isolated samples over real coordinate ranges, which is the case a fully
coalesced msprime run never reaches and which would otherwise be silently wrong.

`missing_heavy` reaches the shape by hand-appending an individual with no edges
(`fixtures.add_isolated_individual`). It does **not** cover half-isolation (one
haplotype isolated, the other carrying ALT), which must still be missing rather
than het; that genotype is pinned by `empiroar-simulation`'s `genotype_oracle`,
not by this fixture. The collision-heavy family accepts an isolated
fixture: there is no tolerance to spread.

## Reading the output

Each case prints one line per check: `OK`, `SKIPPED` with the reason, or `FAIL`
with the first disagreement — including which samples differ and in which
direction. The summary counts all three and the exit code is non-zero if
anything failed, or if nothing was compared.
