---
name: susiex-reference-oracle
description: >-
  Run the empiroar SuSiEx oracle: simulate a multi-ancestry cohort, run
  convert, gwas and `experimental finemap-susiex --export-susiex-inputs`, run
  the SuSiEx reference binary (commit 1db2f58, built from source) on the
  exported regions, and gate status, L, iterations, credible-set membership,
  PIPs, post-hoc probabilities and log Bayes factors; also checks panel LD
  against plink2. Use when changing `crates/empiroar-finemap`, the
  finemap-susiex CLI, region assembly or signed LD, when regenerating the
  checked-in SuSiEx fixtures, or when benchmarking the port against SuSiEx.
  Standalone skill; not part of empiroar-pr.
---

# SuSiEx reference oracle

Harness: [`tests/susiex_reference_oracle/`](../../../tests/susiex_reference_oracle/).
Its README has the full gate table, case list and benchmark numbers.

## Two layers

- **CI, every PR:** `cargo test -p empiroar-finemap --test susiex_reference_fixtures`
  replays checked-in exports under
  `crates/empiroar-finemap/tests/fixtures/susiex_reference/` through the engine
  and compares with the SuSiEx outputs stored beside them. No binary needed.
- **Local, on demand:** `run_oracle.py` regenerates everything end to end and
  runs the real binary. Run it after any change to the model, credible sets,
  post-hoc probabilities, region assembly, the export format, or signed LD.

```bash
cargo build --release -p empiroar-cli --bin empiroar
uv run --no-project python tests/susiex_reference_oracle/run_oracle.py \
  --empiroar target/release/empiroar
```

## Prerequisites and traps

- `bin_static/SuSiEx` is Linux x86-64 only. The harness compiles
  `$SUSIEX_SRC` (default `~/repos/SuSiEx`) and **refuses any commit other than
  `1db2f58`**; check out that commit rather than editing the pin. `$SUSIEX`
  points at a prebuilt binary instead. macOS needs `brew install libomp`
  (`$LIBOMP_PREFIX` overrides the location).
- Keep `-ffp-contract=off` in the build and `--threads 1` on the run. Without
  them, FMA contraction and `omp critical` summation order move the last
  bits and the iteration count can differ by one on a borderline ELBO.
- `--plink` is required by SuSiEx's parser but never read when the
  precomputed `<ld>.ld.bin`, `<ld>_frq.frq` and `<ld>_ref.bim` exist; the
  harness passes a placeholder.
- `convert` normalizes chromosome `1` to `chr1`; regions, the export and
  SuSiEx's `--chr` all use `chr1`. The plink2 LD check strips the prefix to
  match the source `.bim`.
- No msprime: the cohort is numpy-only (GPL dependency kept out of the lock).
  Tag variants after each causal one are what make multi-variant credible
  sets possible; do not remove `tags_per_causal` from the cohorts.

## Reading a failure

1. `status` or `L`/`iterations` mismatch: look at the fit control
   (`model.rs` `fit`, the mult-step schedule, the convergence test) first;
   everything downstream is meaningless until these agree.
2. Membership or lead mismatch with matching PIPs: credible-set construction
   or purity filtering (`credible_sets.rs`).
3. Post-hoc only: `posthoc.rs`.
4. `.snp variants` mismatch: region assembly's presence rules disagree with
   SuSiEx's `var()`; check `assemble.rs`.
5. LD vs plink2: signed LD orientation or sample subsetting, not the model.
6. A failed **precondition** means the simulated case no longer exercises
   what it is named for (for example a seed change lost the credible set).
   Retune the cohort in `cases.py`; do not delete the precondition.

## Regenerating fixtures

```bash
uv run --no-project python tests/susiex_reference_oracle/run_oracle.py \
  --empiroar target/release/empiroar \
  --case fixture-k3-quant --case fixture-k3-binary-mult-step \
  --case fixture-k3-quant-iteration-cap \
  --save-fixtures crates/empiroar-finemap/tests/fixtures/susiex_reference
```

Seeded, so an unchanged engine reproduces them byte for byte; a diff in
`ref.*` means the reference changed, a diff in `pop*` means the export did.
`fixtures_cover_the_reference_outcomes` fails if a regeneration drops the
`FAIL`, `NULL`, multi-variant, multi-set or mult-step coverage.

## Benchmark

`bench.py` (p = 2k/5k/10k, K = 2/3/5 by default) prints wall time and peak
RSS for the port (1 thread and all threads) and for SuSiEx on the export.
The port's number includes LD computation from genotypes; SuSiEx's includes
reading precomputed LD. Time depends on the iteration count as much as on p,
so compare rows by the `L` and `iterations` columns too.

## Binary-trait z source

`measure_zscore_sources.py` compares `beta / se` with the p-value's z per GWAS
`regression_type` and fine-maps under both `--zscore-source` values. Rerun it
after a change to GWAS headline beta/SE policy (SPA, Firth, Fisher's exact) or
to how `empiroar-sumstats` rebuilds a Fisher row's SE, and update the user
guide's binary-trait section if the numbers move. Pass a fresh `--work`
directory: a reused one keeps the previous run's sidecars.
