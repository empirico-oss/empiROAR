---
name: trees-reference-oracle
description: >-
  Run the empiroar trees oracle against tskit's own VCF writer on synthetic
  msprime fixtures. Writes a `.trees` file out with `tskit.write_vcf`, ingests it
  with `convert --from vcf`, and requires that dataset to match the one the
  tree-sequence reader produces from the same file. Use when verifying
  `convert --from trees`, the `empiroar-trees` reader, the site-position
  collision-bump rule, the plan fingerprint, or when the user asks to compare
  empiroar output to real tskit. `convert --from trees` needs a binary built with
  `--features trees`. Standalone skill; not part of empiroar-pr.
---

# Trees reference oracle

External check that empiroar's msprime/tskit `.trees` reader agrees with an
implementation empiroar did not write. Harness lives in
[`tests/trees_reference_oracle/`](../../../tests/trees_reference_oracle/).

## Read this first

`cargo test -p empiroar-simulation` already carries an oracle
(`tests/genotype_oracle.rs`), and it is the one that runs on every PR: it decodes
every genotype a second way, walking *up* the parent array where the
implementation walks *down* the sample lists below a mutation. That catches a
coding slip in either walk.

What it cannot catch is a **shared misunderstanding of the format**. Both walks
are ours, both read the same tskit handle, and both encode the same beliefs about
what a mutation means. If those beliefs are wrong the two agree perfectly and the
suite stays green. This harness is what answers the other question:

```text
.trees fixture ──> tskit write_vcf ──> empiroar convert --from vcf ──> dataset A
               └──> empiroar's tree-sequence reader ──────────────────> dataset B
assert A == B
```

The independence is on the axis that matters. Dataset A's genotypes come from
tskit's own writer, parsed back by a `noodles`-based VCF reader that shares no
code with the trees path. Both sides then land as ROAR, so the *writer* is common
to them — the oracle is over what a tree sequence means, not over the parquet
layer.

## The cargo feature, before anything else

`convert --from trees` is gated on `empiroar-cli/trees`, which forwards through
`empiroar/convert-trees` to `empiroar-convert/trees`. It is in **no** default
set: `tskit` vendors eight C translation units and runs `bindgen` against
`libclang`, and no release binary, image or wheel carries that.

The clap variant is deliberately *not* gated, so a default build parses
`--from trees` and then refuses the run by name at dispatch. **That refusal reads
like a broken oracle and is not.** Build the binary with the feature and pass it
in rather than letting the harness build one:

```bash
uv pip install msprime   # not in uv.lock; see "Prerequisites"
cargo build -p empiroar-cli --bin empiroar --features trees
uv run --no-project python tests/trees_reference_oracle/run_oracle.py \
  --empiroar target/debug/empiroar
```

Any later `cargo build -p empiroar-cli` without `--features trees` overwrites
that same `target/debug/empiroar`, and the next `--empiroar` run then fails every
case at `trees ingest`. Drop `--empiroar` to let the harness build its own.

`cargo build -p empiroar-cli --features empiroar-convert/trees` does **not**
work. Cargo accepts `dep/feature` syntax only for a package's direct
dependencies, and `empiroar-convert` sits two edges below `empiroar-cli`.

## When to run

- Changes to `crates/empiroar-trees/` — above all `plan/` (which rows exist,
  their positions and their REF/ALT labels) and `decode/` (the carrier walk)
- Changes to `crates/empiroar-convert/src/trees_ingest.rs` or its `run` module
- Changes to `--trees` or the `Trees` input format in
  `crates/empiroar/src/cli/args.rs`
- Changes to `crates/empiroar-simulation/src/pipeline/trees_to_roar.rs`
- A `tskit` version bump. The pin is exact (`=0.16.3`) because
  `trees::cursor` encapsulates behavioural quirks of that release; this harness
  is what says whether the semantics moved underneath it
- Before claiming a `.trees` file ingests the way tskit reads it

## Prerequisites

No external *binary* is needed. That is the structural difference from the other
oracles in `tests/` — their reference implementations are programs on `PATH`, and
this one is a Python library.

| Requirement | Used for | If missing |
|---|---|---|
| `msprime`, `tskit` | authoring fixtures and writing the reference VCF | the whole run reports `SKIPPED` |
| `pyarrow` | reading the ROAR parquet back | the whole run reports `SKIPPED` |
| an `empiroar` binary | the ingest under test | built by the harness unless `--empiroar` is passed |

msprime is GPLv3 and is not in the workspace lock. Install it in the process
that runs this harness (`pip install msprime`); do not `uv add` it. A skip on a
default workspace sync is expected. CI does not run this oracle (like the other
reference oracles): run it when changing `crates/empiroar-trees` or the trees convert path.

**An all-skipped run exits non-zero** unless `--allow-all-skipped` is passed,
matching the BGEN and PGEN oracles: a silent skip and a pass must not look alike.
If you report a green run, say which `msprime` and `tskit` versions produced it —
the runner prints both.

Other useful flags: `--workdir DIR` to keep the workspace, `--case NAME` to run
one case.

## What the comparison proves

Per case, and stated as properties rather than a file walk, since the case list
moves:

| Check | What a failure means |
|---|---|
| dataset coding claims | The two `metadata.json` files disagree about minor-allele encoding or reference use, which are the preconditions the normalisation below is only valid under. Fix this before reading any other failure. |
| sample ids and order | The cohort differs, judged against the tree sequence's own individual table rather than against either dataset. |
| variant rows and ids | The `(chrom, pos, ref, alt)` sets differ, or differ from what `variant.alleles` implies. A **position** difference here is usually a collision (see below), not a genotype bug. |
| storage orientation | The two paths made different minor-encoding decisions on the same row. |
| genotype bitmaps | The het, alternate-hom and missing sets differ sample for sample. This is the check the harness exists for. |
| isolated samples | One side's missing set is not the set tskit itself calls isolated at that site (`variant.genotypes < 0`). The only check that judges each side against tskit rather than against the other, so it catches two readers agreeing and both being wrong. |

Rows are keyed on `(chrom, pos, ref, alt)` rather than compared positionally,
because the two paths genuinely order the ALTs of a multiallelic site
differently — the trees path sorts by derived-state bytes so both reference
passes agree, the VCF path follows the ALT column. Ordering *between* sites is
still asserted ascending.

ROAR is read straight out of the parquet by `trees_oracle/roar.py`, written from
the Roaring portable serialization specification rather than ported from the
Rust, so a shared misunderstanding of the container framing does not cancel out.
Do not replace that with a CLI export: both sides are ROAR, and an export would
put the same writer in front of both.

## Fixtures must keep `round(position)` injective

tskit site positions are `f64`; the reader projects them to `u32` base pairs with
`round` and **bumps a colliding site to the next free bp**
(`crates/empiroar-trees/src/plan/positions.rs`). That rule is order-dependent by
construction.

`tskit.TreeSequence.write_vcf` takes a `position_transform`, but it is a pure
function over the position array and cannot express an order-dependent bump. A
colliding fixture would therefore put the two sides on different base pairs, and
because the comparison is keyed on position, the symptom is a row present on one
side and absent on the other rather than a clean mismatch.

`fixtures.assert_comparable` recomputes the projection before a fixture is
written and refuses one that collides, that rounds below bp 1, or that carries a
site implying no ROAR row. **A fixture refusal is the harness working.** Do not
relax it to make a case run; a collision-heavy family is the bump rule's own
problem and needs a comparison strategy that is not position keying.

Two more fixture constraints exist for the same reason — they remove a known
reason for the two sides to disagree about something other than genotypes:

- Fixtures use `msprime.JC69()` so allele states are nucleotides, and
  `assert_sites_are_comparable` refuses one that ever produced a binary `0`/`1`
  state. The ingest takes the default `require-nucleotide` labelling and would
  refuse the same state, so it is never silently relabelled onto `A`/`C`/`G`/`T`
  while `write_vcf` emits `0` and `1` verbatim.
- No path here supplies a reference FASTA, so no row should be reference-swapped,
  and the normaliser refuses rather than corrects a row that is.
- A site whose mutations *all* revert to the ancestral state is refused, and this
  one is not a genotype hedge: the reader is right to emit no row for it, but
  tskit writes it as a monomorphic `ALT=.` record that `convert --from vcf`
  refuses outright, so no reference dataset can be built to compare against. A
  site with *some* reverting mutation is fine and is what `reverting_mutations`
  exists for; the zero-row site is covered in `crates/empiroar-trees` instead.

## Interpreting a failure

1. A failure names the case, the check and the first disagreement, including
   which samples differ and in which direction.
2. Check whether `cargo test -p empiroar-simulation` (the internal oracle) also
   fails. If it does, the bug is in one of the two walks and the tskit tables are
   the arbiter. If it does not, the two walks agree and the belief they share is
   what is wrong — which is precisely the class this harness exists for.
3. A **position** disagreement is the collision rule until proven otherwise.
4. A **missingness** disagreement on an isolated sample is a real failure, not a
   known gap. The reader emits tskit's `isolated_as_missing` semantics: a sample
   with no parent and no children over a tree's interval is stored as a missing
   call, and an individual with *either* haplotype isolated is missing. Read the
   `isolated samples` check first — it says which side disagrees with tskit,
   which `genotype bitmaps` cannot. Start at
   `crates/empiroar-trees/src/plan/isolation.rs` (which sample nodes are
   candidates, from edge coverage) and its per-tree resolution cache in
   `src/source.rs`. This was a divergence the harness once pinned as expected;
   see the harness README for what changed.

## What not to conclude from a green run

- **Not** that the reader handles colliding positions, for any case in the
  collision-free family. Those fixtures are built so rounding is injective, which
  is what puts the bump rule out of their reach. Check which family the cases you
  ran belong to before claiming that rule is covered.
- **Not** that *simulated* missingness is handled. `missing_heavy` proves the
  reader agrees with tskit about an **isolated** sample — an ancestry gap in the
  input, over a whole tree interval. `add_missingness`, which masks calls over an
  already-written dataset, is a separate operation with its own tests in
  `empiroar-simulation`; no case here runs it.
- **Not** that a whole-genome run's reverting sites are covered in proportion.
  `reverting_mutations` reaches the shape from an ordinary JC69 run, but a small
  fixture holds a handful of reverting sites; the count is printed on each case's
  `variant rows` line, so read it rather than assuming it.
- **Not** that a reference-aligned ingest agrees with anything external, unless a
  case you ran passed `--reference`. The plan is exercised on every run — the rows,
  positions and allele labels a case compares are its output — but the *fingerprint
  check* between the reference pass and the ingest pass has no second pass here to
  fire against. That is covered by the Rust tests over `empiroar-trees` and
  `empiroar-simulation`.

## Adding a case

Cases live in `tests/trees_reference_oracle/trees_oracle/cases.py`, fixtures in
`fixtures.py`. Hand-place the topology when the shape is the point — a
coalescent run produces nested mutations and 3-ALT sites only at rates that make
the fixture large and seed-dependent, and the nesting relation is exactly what a
reader that unions each mutation's subtree gets wrong while still emitting a
plausible biallelic row. Every new fixture must pass `assert_comparable`, and
must put its samples in more than one call class: both hom classes swapping is a
failure mode a check over homozygotes alone passes with.
