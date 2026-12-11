---
name: plink-reference-oracle
description: >-
  Run the empiroar PLINK reference-alignment oracle against PLINK 1.9 on synthetic
  fixtures (Aligned, Swapped, Mismatch, Ambiguous, Multiallelic, indel). Validates
  conversion_report.json, roar round-trip export, BIM/BED parity, and PLINK --freq.
  Use when verifying --reference behavior, reference-aware convert/export changes,
  or when the user asks to compare empiroar output to real PLINK. Standalone skill;
  not part of empiroar-pr.
---

# PLINK reference-alignment oracle

End-to-end check that empiroar `--reference` convert + `--to plink` export matches
original PLINK input on synthetic data. Harness lives in
[`tests/plink_reference_oracle/`](../../../tests/plink_reference_oracle/).

## When to run

- Changes to `convert/`, `plink_export`, reference FASTA lookup, or alignment columns
- User asks to validate against PLINK or to run the oracle / temp workspace

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **PLINK 1.9** | Set `PLINK=/path/to/plink`. Search common paths if unset. |
| **bash, perl, jq** | Fixture generation and comparison (no Python required). |
| **empiroar binary** | Script runs `cargo build -p empiroar-cli --bin empiroar` (debug). |

macOS first run after browser download:

```bash
xattr -d com.apple.quarantine "$PLINK"
```

## Run

```bash
export PLINK=/path/to/plink
# optional: export WORKDIR=/tmp/my-oracle-run

bash tests/plink_reference_oracle/run_oracle.sh
```

On success, the script prints a temp workspace path (`mktemp`) with fixtures, roar
outputs, exported PLINK, and PLINK freq files for inspection.

Regenerate fixtures only:

```bash
bash tests/plink_reference_oracle/generate_fixtures.sh /tmp/fixtures
```

## Cases exercised

| Fixture | `--reference` | Validates |
|---------|---------------|-----------|
| `snv` | yes | 3 kept (2 Aligned, 1 Swapped); 3 skipped (Mismatch×2, Ambiguous) |
| `snv` | no | All 6 kept (`NoReference`) |
| `indel` | yes | 1 Aligned indel kept |
| `multiallelic` | yes | Report-only skip (PLINK cannot read comma alleles) |

Reference sequence for `snv`: `ACGTACGTACGTACGTACGT` on chrom `1`.

## What each check proves

1. **`conversion_report.json`** — skip/keep tallies match expected JSON
2. **`metadata.json`** — variant count without `--reference`
3. **BIM A1/A2** — export restores original PLINK allele labels (round-trip contract)
4. **BED payload** — kept-variant blocks byte-identical to input (not PLINK `--make-bed`, which reorders A1/A2)
5. **PLINK `--freq`** — MAF and NCHROBS match between input subset and export

## If a case fails

1. Read stderr lines from `compare_with_plink.sh` (BIM, BED, or freq mismatch).
2. Inspect `$WORKDIR/runs/<fixture>/ref_<true|false>/`:
   - `roar/conversion_report.json`
   - `exported.{bed,bim,fam}`
   - `plink_work/input.frq` vs `plink_work/exp.frq`
3. Compare with Rust integration tests in
   `crates/empiroar/tests/convert/reference_alignment_test.rs`.
4. Do not “fix” the oracle by comparing via PLINK `--make-bed` on the original —
   that flips major/minor and false-fails correct exports.

## Scripts (canonical)

| Script | Role |
|--------|------|
| `run_oracle.sh` | Driver: build, fixtures, all cases |
| `generate_fixtures.sh` | Synthetic BED/BIM/FAM + FASTA + expected JSON |
| `compare_with_plink.sh` | BIM/BED/freq oracle vs input |
| `README.md` | User-facing detail |

`generate_fixtures.py` / `compare_with_plink.py` are optional; **bash path is canonical**.

GWAS allele columns are outside that convert oracle. `compare_gwas_effect_allele.py`
converts the `snv --reference` fixture and compares the swapped row's
`effect_allele` / `beta` to `plink2 --glm allow-no-covars` (quantitative, no
covariates). Set `PLINK2` if `plink2` is not on `PATH`.

## PR test plan snippet

If documenting verification in a PR, optional checklist line:

```markdown
- [ ] `bash tests/plink_reference_oracle/run_oracle.sh` (PLINK 1.9 oracle)
```
