---
name: meta-reference-oracle
description: Run the empiroar meta-analysis oracle in all three layers - the in-crate Tier 1/2/3 gates (50-digit reference, PLINK 1.9 print-exact, PLINK doubles), the PLINK `--meta-analysis` probe and fixture generators, and the end-to-end `run_oracle.py` that drives `empiroar meta` over a synthetic GWAS Parquet tree and checks every written row against a 50-digit reference and PLINK 1.9. Use when a change touches `crates/empiroar-gwas/src/meta/**`, `crates/empiroar-gwas/src/stats.rs`, the meta CLI args, or the GWAS replay read path, or when the user asks to compare `empiroar meta` to PLINK 1.9. Standalone skill; not part of empiroar-pr.
---

# Meta reference oracle

## When to use this

Invoke when a change touches any of:

- `crates/empiroar-gwas/src/meta/**` (aggregators, replay reader, contribution
  classification, sink, result record)
- `crates/empiroar-gwas/src/stats.rs` (`erfc`, `chi2_sf`, the normal tail)
- the `meta` flags in `crates/empiroar/src/cli/args.rs`,
  `crates/empiroar/src/cli/meta.rs` or `crates/empiroar/src/cli/commands/meta.rs`
- the GWAS physical schema or run-metadata sidecar that replay reads

The in-crate gates run in CI with every `cargo test`. The probe, the
generators' `--check` and the end-to-end run are local checks.

## Run it

In-crate gates (Tier 1: 50-digit reference; Tier 2: print-exact vs PLINK's
`.meta`; Tier 3: PLINK's read-back doubles). No PLINK needed:

```bash
cargo test -p empiroar-gwas --lib -- meta::plink_oracle mp_reference
```

PLINK behaviour the fixtures rely on, and fixture freshness:

```bash
uv run tests/meta_reference_oracle/measure_plink_meta_precision.py [--plink PATH]
uv run tests/meta_reference_oracle/refresh_mp_reference.py --check
uv run tests/meta_reference_oracle/refresh_plink_reference.py --check
```

End to end through the CLI:

```bash
cd tests/meta_reference_oracle
uv run run_oracle.py                                   # builds the debug CLI
uv run run_oracle.py --empiroar ../../target/debug/empiroar --workdir /tmp/mo
```

`--case fe|re_dl|fe_subset_min3|re_dl_subset_min3` runs one case;
`--plink PATH` picks the PLINK binary. Without `--empiroar` the CLI is built
and taken from `$CARGO_TARGET_DIR/debug` (default `target/debug`).

## Requirements

PLINK 1.9 on `PATH` as `plink1.9` or `plink`, or `PLINK_BIN` / `--plink`.
On Ubuntu `sudo apt-get install plink1.9`; elsewhere
`tests/end_to_end_tests/scripts/install_plink1.9.sh`. Verified against
PLINK v1.90b7.2 (11 Dec 2023). `uv` for the Python side (`pyarrow`, `mpmath`).

## Skip semantics

- `run_oracle.py`: an explicit `--plink` / `PLINK_BIN` that does not resolve,
  or a PLINK that is not 1.9, is a hard error. No PLINK on `PATH` marks Tier 2
  SKIPPED (Tier 1 still runs) and exits 2 unless `--allow-skip`. Exit 1 on any
  FAIL.
- The probe exits non-zero without PLINK unless `--allow-skip`.
- A skip is not a pass. When reporting a green run, name the PLINK version.

## Reading a failure

| Check | What a failure means |
|---|---|
| tier 1 row set (`written, but fewer than N cohorts pool it` / `no row written`) | The replay reader pooled a row it should have excluded, dropped one it should have pooled, or the `--min-cohorts` gate moved. The message names the variant's fixture class. `no row written` on a `dominant_weight` variant in an `IVW_RE_DL` case means the DerSimonian-Laird `c` cancelled to 0 (see `dl_c` in `aggregator.rs`). |
| tier 1 `direction` / `cohorts_included` | Cohort order is not the sidecar order (or the `--cohorts` order). |
| tier 1 `meta_beta` / `meta_se` / `meta_z` in f32 ulp | The pooled value or its `f32` narrowing changed. Run the in-crate Tier 1 first: it isolates the aggregator from the read path. |
| tier 1 `meta_p_value` / `meta_q` / `meta_i2` | Outside the derived bound plus the measured `erfc` / `gamma_ur` budgets; check `stats.rs`. The bounds are mirrored in `meta_oracle/bounds.py` and must change with `precision_bounds.rs` / `mp_reference_tests.rs`. |
| tier 1 sidecar counters | A drop or skip counter disagrees with the fixture's labelled exclusions. |
| tier 2 field mismatch | The printed field differs from ours outside the tie rule and the print-straddle window. Compare with the in-crate Tier 2 on the checked-in fixtures. |
| tier 2 `below P_FLOOR` | PLINK printed a subnormal or `0`; ours must be exactly `1e-308`. |

## What not to conclude from a green run

- **Not** parity on swapped alleles: PLINK matches SNP names and flips swapped
  A1/A2; replay keys on the literal `genetic_entity_id`. The fixture has one
  orientation per variant.
- **Not** coverage of Firth / Fisher rows, whose meta SE is derived from
  `chi_square`; the e2e fixture omits them.
- **Not** parity with PLINK's own random-effects doubles on high-`W/c` rows:
  PLINK's observed doubles are consistent with the textbook
  `c = W - sum(w^2)/W`, which cancels there, so its `BETA(R)` / `P(R)`
  doubles carry an error empiroar's do not.
  Printed at 4 digits the two agreed on every e2e row; the doubles are
  compared in-crate (Tier 3).

Licensing: PLINK behaviour here is observed output of the released binary
only.
