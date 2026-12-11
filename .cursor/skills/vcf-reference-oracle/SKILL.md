---
name: vcf-reference-oracle
description: >-
  Run the empiroar VCF/BCF oracle against bcftools on synthetic fixtures (biallelic
  SNV, indel, 3-ALT split, DS-only, GP-only, half-call, missing-heavy, wrong REF,
  3-shard cohort glob). Validates vcf_ingest_report.json tallies, per-sample GT,
  AC/AN, bcftools index on the export, the pre-write cohort refusals, and a
  VCF->ROAR->VCF->ROAR round trip. Use when verifying `convert --from vcf` or
  `convert --to vcf`, genotype-decoding semantics, multiallelic splitting, or when
  the user asks to compare empiroar output to real bcftools. Standalone skill; not
  part of empiroar-pr.
---

# VCF/BCF reference oracle

End-to-end check that `empiroar convert --from vcf` and `convert --to vcf` agree
with bcftools on synthetic data. Harness lives in
[`tests/vcf_reference_oracle/`](../../../tests/vcf_reference_oracle/).

## When to run

- Changes to `crates/empiroar-vcf/` — above all `semantics.rs` (GT/DS/GP decoding,
  multiallelic split, ploidy, half-calls) and `write.rs` (header, sinks)
- Changes to `crates/empiroar-convert/src/vcf_ingest.rs` or the `--to`/`--from`
  mode matrix in `crates/empiroar/src/cli/commands/convert.rs`
- A `noodles` version bump — `DS` is read through the untyped `Samples::as_ref()`
  escape hatch, so a breaking change there fails at *runtime*, not at compile time
- User asks to validate against bcftools or to run the oracle

## Prerequisites

| Requirement | Notes |
|---|---|
| **bcftools** | On `PATH`, or set `BCFTOOLS=/path/to/bcftools`. |
| **bgzip, tabix** | Ship with htslib alongside bcftools. |
| **jq** | Expected-JSON comparison. |
| **empiroar binary** | Script runs `cargo build -p empiroar-cli --bin empiroar` (debug). |

`bcftools +fill-tags` is a plugin. Without a working `BCFTOOLS_PLUGINS` the
AC/AN check reports **SKIPPED** and the rest of the oracle still runs — a skip is
printed loudly rather than passing quietly.

## Run

```bash
# export BCFTOOLS=/opt/homebrew/bin/bcftools   # only if bcftools is not on PATH
# export WORKDIR=/tmp/my-vcf-oracle            # optional fixed workspace

bash tests/vcf_reference_oracle/run_oracle.sh
```

On success the script prints a temp workspace path (`mktemp`) holding fixtures,
roar datasets, exported VCFs, and every bcftools intermediate.

Regenerate fixtures only (works without htslib; writes plain `.vcf`):

```bash
bash tests/vcf_reference_oracle/generate_fixtures.sh /tmp/fixtures
```

## Cases exercised

| Fixture | Validates |
|---|---|
| `snv` | 4 biallelic SNVs from `GT`, one phased; full GT + AC/AN parity |
| `indel` | a deletion and an insertion, both already left-aligned |
| `missing_heavy` | mostly no-calls, including a variant with `AN=0` |
| `multiallelic` | one 3-ALT site → 3 rows, other ALTs folded to REF |
| `ds_only` | `--hard-calls dosage` at distance 0.5: `DS` exactly on `0.5` and `1.5`, and outside `[0, 2]` |
| `gp_only` | `--hard-calls probability`: `GP` argmax at, just below, and tied under the `0.9` floor |
| `half_call` | `./1` → no-call; haploid `1` → `1/1` |
| `ref_mismatch` | a wrong REF is tallied, never dropped or relabelled |
| `cohort` | 3-shard glob → one dataset |
| refusals | a foreign sample set, an overlapping span, and a `DS` header with no `--hard-calls`, each refused pre-write |
| round trip | VCF → ROAR → VCF → ROAR on `snv` and `multiallelic` |

Reference for every fixture: `ACGT` repeated to 40 bp, so the base at 1-based
position `p` is `"ACGT"[(p - 1) % 4]`.

## What each check proves

1. **`metadata.json`** — emitted row count, which after a multiallelic split is
   *not* the input's line count
2. **`vcf_ingest_report.json`** — `hard_calls` (the rule and the `FORMAT` field
   it read), `rows`, and what the reference check found, with `metadata.json`
   recording the same `hard_calls`. None of the tallies is recoverable from the
   parquet files afterwards, which is why they are asserted field by field
3. **`bcftools index` on the export** — the `##contig` lines are real. The
   hand-rolled writer this path replaced emitted none, so its output could not be
   indexed at all
4. **`bcftools query -l`** — sample set and order survive
5. **`bcftools stats`** — record count
6. **sites** — the split agrees with `bcftools norm -m-any` at the site level
7. **per-sample `GT`** — against the normalised input where the input has a `GT`
   to be an oracle for, and against a hand-derived `expected.json` where it does
   not
8. **`AC`/`AN`** — `bcftools +fill-tags` agrees on both sides
9. **refusals** — a cohort-level violation aborts with **no part files written**;
   a post-write failure would leave a half-dataset the next append would extend
10. **round trip** — the export is a faithful representation of what was stored,
    not merely a readable file

## If a case fails

1. Read the stderr lines from `compare_with_bcftools.sh`; each names a diff file.
2. Inspect `$WORKDIR/runs/<fixture>/`:
   - `roar/metadata.json`, `roar/vcf_ingest_report.json`
   - `export.vcf.gz`
   - `bcftools/{sites,gt,counts,expected_gt}.diff`, `bcftools/input_norm.vcf.gz`
3. Cross-check the Rust decode table in `crates/empiroar-vcf/tests/vcf/` — the
   semantics tests there are the specification, and the oracle is the second
   opinion.
4. **Do not "fix" the oracle by comparing against un-normalised input** at a
   multiallelic site. empiroar emits one row per ALT; the input has one row with
   three. `bcftools norm -m-any` on the input is mandatory, and it is the VCF
   analogue of the PLINK skill's `--make-bed` warning.
5. **Do not loosen the GT canonicaliser** to make a diff pass. It exists to strip
   phasing and sort alleles — representation, not semantics. If a real genotype
   disagrees, that is a bug in the decoder or the writer.
6. A `gt_diffable: false` fixture's expectation is hand-derived on purpose. If it
   disagrees with the implementation, work out which is right from the VCF spec
   before touching either.

## What deliberately does not survive ingest

`INFO`, `QUAL`, `FILTER`, dosages, posteriors, and the source VCF `ID` — rewritten
to `chrom:pos:REF:ALT`, because after a multiallelic split one VCF line yields N
rows that would otherwise share one id. **rsIDs do not round-trip.** A failing
round-trip assertion about ids is the oracle working correctly.

## PR test plan snippet

```markdown
- [ ] `bash tests/vcf_reference_oracle/run_oracle.sh` (bcftools oracle)
```
