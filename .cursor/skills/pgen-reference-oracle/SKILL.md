---
name: pgen-reference-oracle
description: Run the empiroar PGEN oracle against real plink2 on synthetic filesets (common, wide, missing-heavy cohorts exercising raw, one-bit, difflist and LD-compressed records). Validates `--from pgen` against `plink2 --export vcf`, proves `plink2 --validate` accepts a `--to pgen` fileset, checks a PGEN->ROAR->PGEN round trip with `plink2 --pgen-diff include-missing`, and requires `--hard-calls file` over a plink2 dosage fileset to equal its `erase-dosage` twin. Use when verifying `convert --from pgen` or `--to pgen`, PGEN record decoding, dosage-track handling, the two-bit code tables, or when the user asks to compare empiroar output to real plink2. Standalone skill; not part of empiroar-pr.
---

# PGEN reference oracle

## When to use this

Invoke when a change touches any of:

- `crates/empiroar-pgen/**`
- `crates/empiroar-convert/src/pgen_ingest.rs` or `pgen_export.rs`
- the `--pgen*` flags in `crates/empiroar/src/cli/args.rs`
- `empiroar_storage::fileset` (the PGEN export publishes through it)

It is **not** part of the standard PR flow. `cargo test -p empiroar-pgen` is the
gate that runs on every PR; this answers the separate question of whether real
`plink2` agrees.

## Run it

```bash
python3 tests/pgen_reference_oracle/run_oracle.py
```

Reuse an existing binary and keep the workspace when iterating:

```bash
cargo build -p empiroar-cli --bin empiroar
python3 tests/pgen_reference_oracle/run_oracle.py \
  --empiroar target/debug/empiroar --workdir /tmp/pgenoracle
```

`--case small|wide|missing_heavy` runs one cohort. `--skip-refusals` drops the
refusal cases. The `hard calls` case (`--hard-calls file` over a plink2 dosage
fileset against its `erase-dosage` twin) always runs.

The script needs only the standard library. If `uv run` fails syncing the
workspace environment, `uv run --no-project` runs it without one.

## Requirements

`plink2` on `PATH`, or `PLINK2=/path/to/plink2`. Nothing else. Verified against
PLINK v2.0.0-a.7.4.

Every check `SKIPPED` and a zero exit is **not** a pass — the runner exits
non-zero when nothing was compared, unless `--allow-all-skipped` was passed.
If you report a green run, say which tool version produced it.

## Reading a failure

| Check | What a failure means |
|---|---|
| `empiroar --from pgen matches plink2 --export vcf` | The decoder disagrees with plink2 about an encoding plink2 emits. Check which record types the cohort produced before assuming it is the LD path. |
| `the round trip matches the generated genotypes` | empiroar and plink2 may agree with each other and both be wrong; this compares against the generator's own truth. |
| `plink2 --validate accepts our fileset` | The writer produced a file plink2 will not read. Usually a difflist over the format's length cap (`N/8` standalone, `N/16 - 1` inside a 1-bit record) — such a record decodes perfectly through plink2's own reader, `--export vcf` and `--pgen-diff`, and only `--validate` refuses it. |
| `.pgen size is at or below plink2` | The chooser stopped choosing. Compare record-type tallies before assuming the encoder is wrong; a cap that is too tight shows up here as a size regression rather than a failure. |
| `the round trip keeps every sample and variant` | Rows or columns were dropped. `--pgen-diff` compares only the overlap and would not notice. |
| `plink2 --pgen-diff reports no discordance` | Genotypes changed across the round trip. Note the report is run with `include-missing`, so a call that went missing in one direction counts. |
| `plink2 wrote dosage tracks, including behind LD-compressed records` | The fixture stopped exercising the case: plink2 wrote no dosage track, no LD-compressed record on a dosage-carrying base, or a phase track. Fix the fixture before reading the equality check. |
| `--hard-calls file equals the plink2 erase-dosage dataset` | Reading the hard-call track of a dosage fileset disagrees with the same fileset after `--make-pgen erase-dosage`. Usually a decoder that reads past its main track or an LD base resolved by the full type byte rather than its main-track bits. |
| `refuses: …` | Either the ingest accepted a file or rule it cannot represent, wrote a dataset before refusing, or the refusal did not name the `plink2` command that avoids it. |

## What not to conclude from a green run

- **Not** that the output is byte-identical to `plink2 --make-pgen`. Both write
  mode `0x10` with the same encodings and the `size` cohort comes out the same
  length, but where two encodings tie for a variant, which one is picked is an
  implementation choice. Equivalence here is semantic.
- **Not** that plink2 exercised every encoding on the *read* side. plink2
  chooses the fixtures' encodings and emits no 1-bit records on any cohort here,
  so the ingest path for those is covered by the hand-built byte fixtures in
  `crates/empiroar-pgen/tests` rather than by this harness. Check the ingest
  report's per-encoding tallies before claiming a read path was exercised.

## Adding a case

Cohorts live in `tests/pgen_reference_oracle/pgen_oracle/fixtures.py` in the
`COHORTS` table. Every one must carry **missing calls at a realistic rate**,
spread unevenly, and all four call classes in every variant: both known
inversion traps swap hom-REF with hom-ALT, so a check over homozygotes alone
passes with either bug present, and a difflist that drops an entry is invisible
when every neighbouring sample holds the same call.

Fixtures are generated as VCF and turned into PGEN by **plink2**, never by this
repository. That is what makes the harness read the encodings plink2 actually
chooses rather than the ones we would have written.
