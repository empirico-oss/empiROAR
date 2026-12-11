---
name: bgen-reference-oracle
description: >-
  Run the empiroar BGEN oracle against plink2, bgenix, and qctool on synthetic
  fixtures (layout 1, layout 2 zlib/zstd, 8- and 16-bit, multiallelic,
  missing-heavy, external .sample, export round trip). Validates block offsets
  against bgenix's own index, genotype parity against plink2, and that a
  `--to bgen` export is readable by tools other than empiroar, plus hard-call
  edge parity: `--hard-calls dosage` against plink2 and `--hard-calls
  probability` against PLINK 1.9 at every window edge and the probability
  floor. Use when verifying `convert --from bgen` or `convert --to bgen`,
  `--hard-calls` for BGEN, the layout/compression framing, or when the user asks
  to compare empiroar output to real BGEN tools. Standalone skill; not part of
  empiroar-pr.
---

# BGEN reference oracle

End-to-end check that `empiroar convert --from bgen` and `convert --to bgen`
agree with the tools the ecosystem uses. Harness lives in
[`tests/bgen_reference_oracle/`](../../../tests/bgen_reference_oracle/).

## Read this first

This harness is **not** the primary correctness gate. That is
`cargo test -p empiroar-bgen`, whose fixtures are hand-built byte sequences with
expected values taken from the BGEN v1.2 specification. Those tests need no
external tool, run on every PR, and are what catches a mis-scaled probability or
a mis-ordered genotype vector.

What this harness adds is the question those tests cannot answer: *does anyone
else agree?* A reader can be perfectly self-consistent and still be wrong about
whether layout 2's `C` includes the `D` field it precedes — the round trip passes
and every other program rejects the file.

## When to run

- Changes to `crates/empiroar-bgen/` — above all `semantics.rs` (the
  probability→call table, the colex ordering, the bit reader) and `spec.rs` (the
  header and the block framing)
- Changes to `crates/empiroar-convert/src/bgen_ingest.rs` or `bgen_export.rs`
- Changes to the `--from`/`--to` mode matrix in
  `crates/empiroar/src/cli/commands/convert/mode_matrix.rs`
- Before claiming a BGEN file empiroar wrote is readable elsewhere
- User asks to validate against plink2/bgenix/qctool

## Prerequisites

| Tool | Used for | If missing |
|---|---|---|
| `plink2` | fixture generation; BGEN → BED genotype parity | those checks report `SKIPPED` |
| `bgenix` | independent block offsets from its own `.bgi` | that check reports `SKIPPED` |
| `qctool` | independent parse of the same file | that check reports `SKIPPED` |
| PLINK 1.9 | `--hard-calls probability` edge parity on BGEN v1.1 | those checks report `SKIPPED` |

Set `PLINK2`, `BGENIX`, or `QCTOOL` to point at a binary not on `PATH`, and
`PLINK_BIN` for PLINK 1.9. Without `PLINK_BIN` the oracle uses
`tests/end_to_end_tests/external_bins/plink1.9/plink`, where
`tests/end_to_end_tests/scripts/install_plink1.9.sh` installs it, then `plink`
on `PATH`; a binary that does not report v1.9 is not used, and an explicit
`PLINK_BIN` is the only place looked. The hard-call edge checks need both
plink2 and PLINK 1.9: when either skips, the run exits 1 and names the missing
tool, unless `--allow-missing-tools` is passed.

**plink2 zlib export is broken** in several builds (truncated `bgen-1.2`
payloads). This harness does **not** use plink2 to generate zlib fixtures; it
builds them from the specification. Prefer the official arm64 plink2 binary for
`bgen-1.3` / `bgen-1.1` export and for reading BGEN back to BED.

**None of these ship with the repo, and on a machine without them the run exits
non-zero** with "nothing was actually compared" rather than reporting success.
That is deliberate: an all-skipped run and a passing run must not look alike.
Pass `--allow-all-skipped` when a toolless run is expected.

## Run

```bash
uv run tests/bgen_reference_oracle/run_oracle.py
```

Useful flags:

- `--workdir DIR` keep the workspace rather than a temp directory
- `--empiroar PATH` skip the `cargo build`
- `--case NAME` run one case
- `--allow-all-skipped` exit zero when no tool was found
- `--allow-missing-tools` exit zero when an edge check skips for want of plink2 or PLINK 1.9

## Cases exercised

| Case | Validates |
|---|---|
| `layout2_zlib_8bit` | the modern default shape |
| `layout2_zstd_8bit` | zstd payloads |
| `layout2_zlib_16bit` | a wider bit depth |
| `layout1` | the v1.1 layout, whose uncompressed blocks carry **no length prefix** |
| `multiallelic` | a two-ALT site becoming two ROAR rows |
| `missing_heavy` | explicit missingness, including an all-missing variant |
| `external_sample` | identifiers from an Oxford `.sample` rather than embedded |
| `export_round_trip` | `--to bgen` re-read by all three external tools |
| `edges_bgen_v11` | BGEN v1.1: probability floor 0.9, the 0.1 dosage window edges, most-probable vs nearest-dosage splits |
| `edges_layout2_16bit` | both sides of every 0.1 window edge at 16 bits, and the splits |
| `edges_layout2_24bit_quantization_gap` | dosages 3e-6 from each edge, inside plink2's 1/16384 rounding |

## What each check proves

- **`bgenix` block offsets** — the highest-value check. `bgenix` builds its own
  index; each `file_start_position` must match where empiroar's scan anchored.
  This is what catches an off-by-four in the `C`/`D` framing, which produces
  plausible calls and an unreadable file.
- **`plink2` genotype parity** — an independent decode of the same probabilities.
  Every fixture puts its four samples in four *different* call classes, because
  both known orientation traps swap hom-ref with hom-alt and a check over
  homozygotes alone would pass with either bug present.
- **`qctool` parse** — a third implementation, so a misreading shared between
  empiroar and plink2 still fails.
- **Export acceptance** — a file only empiroar can read is not a BGEN, so the
  `--to bgen` output is judged by the other three tools rather than by re-reading
  it ourselves.

- **Hard-call edges** — each tool is held to a model of its own rule first
  (empiroar: closed windows on the exact dosage, or the most probable genotype
  at the floor; plink2: the same windows on the dosage rounded half to even to
  1/16384; PLINK 1.9: the most probable genotype at one minus its threshold).
  A call off its own model fails. A difference between the tools passes only
  where the models differ and only in the count the fixture declares, and each
  one is printed. Expected: 0 at 16 bits, 4
  in BGEN v1.1 (dosages exactly half a 1/16384th past an edge), 4 in the 24-bit
  gap fixture; PLINK 1.9 agrees on every call at 0.9 and 0.51.

## Interpreting a failure

A failure names the case, the check, and the first disagreement. Before changing
the reader, check whether the corresponding literal fixture in
`crates/empiroar-bgen/tests/bgen/` also fails: if it does, the bug is in the
decode table and the specification is the arbiter; if it does not, the bug is in
the framing or the container, and `bgenix`'s offsets will usually say where.
