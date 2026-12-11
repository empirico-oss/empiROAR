# PGEN reference oracle

Checks that `empiroar convert --from pgen` and `--to pgen` agree with PLINK 2
itself.

## What this is for, and what it is not

The load-bearing correctness gate for PGEN is `cargo test -p empiroar-pgen`:
those tests decode **hand-built byte fixtures** whose expected values come from
the PLINK 2 specification rather than from this implementation. They need no
external tool and they run on every PR.

This harness answers a different question: *does the tool everyone else uses
agree?* A reader can be self-consistent and still wrong — about whether a
difflist's group sizes are biased by 63, say — and a round trip through its own
writer would pass while every other program rejected the file. Only an external
tool catches that.

## Prerequisites

| Tool | Used for | If missing |
|---|---|---|
| `plink2` | building every fixture, and every comparison | every check reports `SKIPPED` |

Set `PLINK2` to point at a binary that is not on `PATH`. A run where everything
skipped exits non-zero unless `--allow-all-skipped` is passed, because a silent
all-skip is indistinguishable from a pass.

Verified against **PLINK v2.0.0-a.7.4**. The format is pinned to the published
PGEN specification (plink-ng `946e0a6c1027675ea057712e54346e2e947cf788`),
recorded beside the byte literals in `crates/empiroar-pgen`.

## Run

```bash
python3 tests/pgen_reference_oracle/run_oracle.py
```

Useful flags:

- `--workdir DIR` keep the workspace instead of a temporary directory
- `--empiroar PATH` use an existing binary instead of `cargo build`
- `--case NAME` run one cohort
- `--skip-refusals` skip the refusal cases
- `--allow-all-skipped` exit zero when plink2 was not found

## Re-deriving the difflist caps

```bash
python3 tests/pgen_reference_oracle/measure_difflist_caps.py
```

Separate from `run_oracle.py` because it answers a question about plink2 rather
than about this repository, and takes longer than a check should. It reports the
longest difflist plink2 accepts at each cohort size and exits non-zero if that
disagrees with `max_difflist_entries` in `crates/empiroar-pgen/src/encode.rs`.
Run it when a plink2 upgrade makes the export start failing `--validate`.

## Cases

Every fixture is generated as a VCF and turned into a PGEN by **plink2**, not by
this repository — so the harness reads the record encodings plink2 actually
chooses rather than the ones we would have written.

| Cohort | Shape |
|---|---|
| `small` | 24 samples, 41 variants, ~6% missing |
| `wide` | 400 samples, 61 variants, ~16% missing |
| `missing_heavy` | 60 samples, 41 variants, ~37% missing |
| `size` | 1000 samples, 2001 variants, ~3% missing, rare-skewed |

Each cohort mixes common variants, ultra-rare ones (which make plink2 emit
difflist records), variants correlated with their neighbour (LD-compressed
records), missing-heavy variants, and one variant that is entirely missing.
Every variant carries all four call classes.

Plus a hard-call case and three refusal cases, whose fixtures really do carry
the track in question because plink2 wrote them:

| Case | Fixture | Expected |
|---|---|---|
| `hard calls` | 200 samples, 120 variants imported with `--vcf … dosage=DS --hard-call-threshold 0.1 --dosage-erase-threshold 0 --import-dosage-certainty 0 --threads 1 --make-pgen`; every third record LD-compressed against a base that carries a dosage track | `--hard-calls file` writes part files byte-identical to converting the same fileset after `--pfile … --threads 1 --make-pgen erase-dosage`, and both record `{"rule":"file","field":"hard-call track"}` |
| refusal, no choice | a dosage fileset (`--vcf … dosage=DS`) | refused before any write: the choice list and the plink2 re-call command |
| refusal, `--hard-calls dosage` | the same fileset | refused with the reason and the plink2 re-call command |
| refusal, phase | a phased fileset | refused naming `erase-phase` |

## What each check proves

- **`empiroar --from pgen` matches `plink2 --export vcf`** — call by call, over
  the same fileset. This is the check that catches a decoder that is wrong about
  an encoding plink2 uses.
- **The round trip matches the generated genotypes** — separately from the check
  above, because empiroar and plink2 could in principle agree on the same wrong
  answer; the generator's own truth cannot.
- **`plink2 --validate` accepts our fileset** — and this is the check that earns
  its keep. A compressed record can decode perfectly everywhere and still be an
  illegal file: the format caps how long a difflist may be, and a record over
  the cap is accepted by plink2's own reader, by `--export vcf` and by
  `--pgen-diff`, and refused only by `--validate`. Nothing in this repository
  would have caught it. The caps are `N/8` for a standalone difflist and
  `N/16 - 1` for the one inside a 1-bit record; they are pinned in
  `crates/empiroar-pgen/tests/pgen/encode_test.rs` and re-derivable with
  `measure_difflist_caps.py` (below).
- **`.pgen` size against `plink2 --make-pgen`** — per member rather than per
  fileset, because our `.pvar` rebuilds the `ID` column as `chrom:pos:REF:ALT`
  and so runs about 1.2x plink2's for reasons that have nothing to do with
  record compression. One combined number would let that mask the `.pgen`.
  Enforced only above 64 KiB, below which the header and companions dominate.
- **The round trip keeps every sample and variant** — checked separately from
  the genotype comparison below, because `--pgen-diff` only compares the
  *overlap*: a round trip that silently dropped a whole chromosome would produce
  an empty report and pass.
- **`plink2 --pgen-diff … include-missing` reports no discordance** — plink2's
  own two-fileset comparison, between the original and ours. `include-missing`
  is load-bearing: without it plink2 does **not** count a genotype that is
  missing on one side and called on the other, which is exactly the discrepancy
  a hard-call pipeline is most likely to introduce.
- **`--hard-calls file` equals the plink2 erase-dosage dataset** — a dosage
  track sits after a record's main track, and `file` decodes the main track and
  skips the rest by record length. `erase-dosage` keeps the same hard-call track
  and drops the dosages, so the two conversions must agree byte for byte. The
  check first reads the PGEN header and fails if plink2 wrote no dosage track,
  no LD-compressed record on a dosage-carrying base, or any phase track: those
  are the records the equality is about.
- **Unsupported tracks, and rules a dosage fileset cannot supply, are refused
  by name** — before any part file is written, and the refusal has to name the
  `plink2` command that avoids it, or the user is holding a file this tool will
  not read with no idea what to do about it.

## What is deliberately not checked

**Byte identity across a round trip.** Both sides write storage mode `0x10`
with the same set of encodings, and on the `size` cohort the two `.pgen` files
come out the same length — but where two encodings tie for a variant, which one
gets picked is an implementation choice rather than a property of the data. So
equivalence here stays semantic, and `--pgen-diff` is how it is measured.

**That plink2 exercised every encoding.** The fixtures are built by plink2 from
VCFs, and plink2 chooses the encodings, so which ones appear is up to it — the
ingest report shows it writes no 1-bit records for any cohort here. Our own
1-bit *reader* was therefore never checked against a plink2-written 1-bit
record before the writer forced the issue. What covers this today is that
`--validate` reads every record we emit, and the encoder's own tests compare
bytes against the specification fixtures.

## Reading the output

Each case prints one line per check: `OK`, `SKIPPED (<tool> not found)`, or
`FAIL` with the first disagreement. The summary counts all three and the exit
code is non-zero if anything failed.
