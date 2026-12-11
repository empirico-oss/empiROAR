# LD-prune scan probe

Establishes the `--indep-pairwise` scan semantics in
`crates/empiroar-ld/src/ld_prune/sweep.rs` by **observing PLINK**, on fixtures
built so that competing algorithms cannot all be right.

Reference comparisons use published documentation, help text, and observed binary output.
This probe is the evidence for the resume cursor, not an assertion of it.

## The question this answers

`sweep.rs` documents a *resume cursor*: each scanner remembers how far it has
conclusively walked, that cursor survives both the fixpoint passes and the
window slides, and it advances only when a partner dies or the window is cleared
— never past a below-threshold pair. Those rules appear in no PLINK manual, and
they are not implied by "drop one of every correlated pair". Yet empiroar needs
them to reproduce the `plink --indep-pairwise` kept set, which it does at
Jaccard 1.000000 on chr21 in both count and kb mode.

So: how would anyone know to write that loop from documentation and observed
output alone?

This is the answer, checked in so it can be re-run rather than taken on trust.
The scan semantics are established here the way any other black-box property
is: construct inputs that vary one thing, and observe what the tool does.

## Prerequisites

| Tool | Used for | If missing |
|---|---|---|
| `plink` (1.9) | the decisive comparison | reports `SKIPPED` and exits non-zero |

Install with `tests/end_to_end_tests/scripts/install_plink1.9.sh`, or point at
your own with `--plink PATH` or `PLINK`. A run where everything skipped exits
non-zero unless `--allow-skip` is passed, because a silent skip is
indistinguishable from a pass.

CI installs the binary and runs this on every PR. No fixture download, no AWS credentials, and no empiroar build: the
probe is pure Python plus one `plink` invocation per fixture, and finishes in
well under a second.

## Run

```bash
tests/end_to_end_tests/scripts/install_plink1.9.sh
python3 tests/ld_prune_scan_probe/measure_scan_semantics.py
```

## Method

Two candidate algorithms are implemented in the script, in Python, from the
behaviour spec and from the obvious alternative — deliberately **not** by
calling into the Rust, since routing both through the code under test would let
one shared misunderstanding satisfy both:

- **eager** — the natural first implementation. Walk in-window pairs in order
  and remove the lower-MAF side of each conflict. Every pair is decided as soon
  as both endpoints are live. No memory of how far a variant has been compared.
- **cursor** — the resume-cursor rules as `sweep.rs` states them.

`cursor_vs_eager` is four variants in scan order `X, Z, Y, W`, with carrier
counts giving MAFs `0.125 / 0.100 / 0.150 / 0.200` — so `W > Y > X > Z` — and
overlaps chosen so exactly three pairs clear the threshold:

```
seq  0     1     2     3
     X     Z     Y     W
     |_____|     |_____|      X-Z (0.333), Y-W (0.335)
     |___________|            X-Y (0.321)

     X-W 0.031, Z-Y 0.023, Z-W 0.002   (all below 0.2)
```

The two models split on this shape:

- **eager** decides `X-Y` in its first sweep while both are live. Y outranks X,
  so **X dies**, and Y later loses to W. Keeps `{W}`.
- **cursor** has X remove Z and stop, because a scanner makes at most one
  removal per pass. Y loses to W in that same pass. When X resumes, its next
  partner Y is already dead, so `X-Y` is **never decided** and X survives.
  Keeps `{X, W}`.

That disagreement is the whole point, so the script asserts it *before*
consulting PLINK — a fixture that has stopped discriminating is a broken probe,
not a passing one.

Three further fixtures are cases both models agree on, so a "cursor matches
PLINK" result cannot be read as an artefact of a probe that only ever builds
cases the cursor wins:

- `control_agree` — one mutually correlated triple; both keep the highest-MAF
  member.
- `threshold_tie` — two variants whose Pearson r² is exactly `0.2`; both live
  (`r² == threshold` is not a conflict).
- `equal_maf_later_dies` — equal carrier counts, r² well above threshold; the
  later variant dies.

Carriers are specified as sample intervals rather than drawn at random.
Independent random sets correlate at r² ≈ 0, so a search would never produce an
above-threshold pair — the overlap has to be built deliberately. Intervals also
make every overlap readable off the page and keep the fixture free of any seed.

## Result

Against **PLINK v1.9.0-b.7.11 64-bit (19 Aug 2025)**:

| Fixture | eager predicts | cursor predicts | PLINK keeps | verdict |
|---|---|---|---|---|
| `cursor_vs_eager` | `{v_W}` | `{v_X, v_W}` | `{v_X, v_W}` | cursor |
| `control_agree` | `{c_hi}` | `{c_hi}` | `{c_hi}` | both |
| `threshold_tie` | `{t_lo, t_hi}` | `{t_lo, t_hi}` | `{t_lo, t_hi}` | both live |
| `equal_maf_later_dies` | `{e_early}` | `{e_early}` | `{e_early}` | later dies |

PLINK keeps a variant that the eager model removes. The resume cursor is not a
detail transcribed from an implementation; it is the algorithm PLINK's own
output selects, and a four-variant fixture is enough to show it. An
exact-threshold pair is not a conflict, and an equal-MAF conflict drops the
later variant.

## Scope

This probe covers the scan rules **as a bundle**, which is all PLINK's output
can speak to: the kept set is the only observable, so it can distinguish
algorithms but not individual cursor clauses. The per-clause layer carries the rest:

- per-clause cursor behaviour — the unit tests in `sweep.rs`, which script the
  pair probe directly and assert where the cursor lands in each case

empiroar's own agreement is deliberately **not** checked here. Keeping this
script down to "PLINK plus two independent readings of the spec" is what makes
it evidence about PLINK rather than a round trip through the code under test.

## When to re-run

- A future PLINK release changes `--indep-pairwise`: this fails, and names which
  model the new binary matches.
- Before touching `sweep.rs`'s cursor or fixpoint rules, to confirm what the
  current behaviour actually has to be.
- Alongside the tie slop in `crates/empiroar-ld/src/ld_prune/pair_rule.rs`,
  whose value is derived from empiroar's own f64 error budget rather than
  inherited — the derivation is in that module's docs. `threshold_tie` is the
  observational check that an exact-threshold pair is not a conflict.
