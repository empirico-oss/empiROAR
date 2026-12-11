# PLINK reference-alignment oracle

Temporary workspace harness that validates empiroar reference-aware PLINK convert
against **PLINK 1.9** on synthetic data covering alignment base cases and edge cases.

Dependencies: `bash`, `perl`, `jq`, `cargo`, PLINK 1.9. No Python required.

## Cases

| Fixture | `--reference` | Variants | Expected |
|---------|---------------|----------|----------|
| `snv` | yes | 6 SNVs | 3 kept (2 Aligned, 1 Swapped), 3 skipped (Mismatch×2, Ambiguous) |
| `snv` | no | 6 SNVs | all 6 kept (`NoReference`) |
| `indel` | yes | 1 indel | 1 kept (Aligned) |
| `multiallelic` | yes | 1 multiallelic SNV | 0 kept, 1 skipped (Multiallelic; report-only, PLINK cannot read comma alleles) |

Reference for `snv`: `ACGTACGTACGTACGTACGT` (chrom `1`).

## Checks per case

1. `conversion_report.json` tallies (with `--reference`) or `metadata.json` variant count (without)
2. empiroar roar → `--to plink` export
3. **PLINK oracle** (`compare_with_plink.sh`):
   - subset original to kept variants via PLINK `--extract`
   - exported `.bim` A1/A2 matches original subset
   - exported `.bed` byte-identical to original subset
   - PLINK `--freq` MAF / NCHROBS match

## Run

```bash
export PLINK=/path/to/plink   # default: `plink` on PATH
# export WORKDIR=/tmp/my-oracle-run   # optional fixed workspace

bash tests/plink_reference_oracle/run_oracle.sh
```

macOS quarantine (first run after browser download):

```bash
xattr -d com.apple.quarantine "$PLINK"
```

On success the script prints the temp workspace path (`mktemp`) for inspection.

## Files

| Script | Role |
|--------|------|
| `generate_fixtures.sh` | Synthetic BED/BIM/FAM + FASTA + expected JSON |
| `compare_with_plink.sh` | PLINK freq + BIM/BED checks |
| `run_oracle.sh` | End-to-end driver |
| `generate_fixtures.py` | Optional Python equivalent (not used by default) |

GWAS result columns (`effect_allele`, `aaf`, `chi_square`, `neg_log10_p_value`)
are checked by [`tests/gwas_field_oracle/`](../gwas_field_oracle/), not by this
harness. Genotype-class counts (hom-ref, het, hom-alt, missing, ALT alleles)
for the no-reference bed decoder are locked by
`plink_allele_count_oracle` in `crates/empiroar-genotype-io` (`--test plink`);
this harness only compares PLINK `--freq` MAF/NCHROBS and needs a PLINK binary.

Regenerate fixtures only:

```bash
bash tests/plink_reference_oracle/generate_fixtures.sh /tmp/fixtures
```
