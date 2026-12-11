# LD window OR-filter PLINK oracle

Validates `empiroar ld`'s OR-combined r2/D' window filtering against an
independent (orthogonal) composite-LD reference. This covers the
`--window-dprime` gate, which emits a pair when it clears `--r2` **OR**
the D' threshold — in particular the rare-variant case where two variants of
very different frequency are in complete LD (`|D'|` near 1) yet have low r2.

## Estimator note (why not `--r2 dprime`?)

empiroar computes **composite** (genotype-covariance) LD. PLINK offers two
different estimator families, and the oracle must compare like-for-like:

- **r²** — validated against PLINK 2.0 `--r2-unphased`, the composite dosage-
  correlation r² (the estimator that matches empiroar, and PLINK 1.x `--r2`
  without a D' modifier). They agree to ~1e-6 on complete data.
- **D'** — PLINK has **no composite D'**: `--r2-unphased` emits no D, and
  `--r2-phased` emits the *haplotype-frequency (EM)* D', a different statistic
  (it diverges from composite D' by up to ~0.8 here). So D' is validated against
  an independent NumPy composite (Weir) reproduction computed directly from the
  fixture genotypes.

PLINK 1.9 `--r2 dprime` is not the oracle: it is the phased/EM path, a different
statistic from empiroar's composite LD.

## What it does

1. Generates a small, missing-free, biallelic PLINK `bed/bim/fam` whose single
   window spans the r2/D' plane (strong LD, a low-r2/high-D' nested pair, and
   near-independent pairs). Variant ids are `chr:pos:ref:alt`, so PLINK's
   `ID_A`/`ID_B` match empiroar's `variant1`/`variant2` exactly.
2. Builds the composite (r2, D') reference for every in-window pair: r² from
   PLINK 2.0 `--r2-unphased --ld-window-r2 0`, D' from the NumPy composite
   reproduction.
3. Converts the same PLINK dataset to a roar dataset (`empiroar convert
   --from plink --ref-from-id`).
4. Asserts empiroar's per-pair r²/D' match the composite references
   (r² < 1e-4, D' < 1e-6).
5. Runs `empiroar ld` under three configs and asserts the emitted pair set
   equals the OR predicate applied to the references. Each gate is independent
   and optional; an omitted gate does not contribute to the OR:

   | config | `--r2` | `--window-dprime` | expected pairs |
   | --- | ---: | ---: | --- |
   | r2 only | 0.2 | (unset) | `r2 >= 0.2` |
   | r2 OR D' | 0.2 | 0.5 | `r2 >= 0.2` OR `\|D'\| >= 0.5` |
   | D' only | (unset) | 0.5 | `\|D'\| >= 0.5` (r2 gate disabled) |

   The "D' only" config omits `--r2` entirely — the modes are
   independent, so no fragile `--r2 1.0` sentinel is needed.

A boundary guard asserts no reference pair sits within `1e-3` of a threshold, so
the exact set comparison is robust to sub-tolerance r2/D' drift.

## Coverage scope

This oracle covers the **unsigned** `--window-dprime` gate (`|D'| >= t`), which
is reference-frame independent and therefore directly comparable to the NumPy
composite D' reference. The **signed** gates — `--window-dprime-signed`
(original-ALT referenced) and `--window-dprime-minor` (subset-minor referenced) —
are covered end to end by the sibling
[`ld_window_dprime_minor`](../ld_window_dprime_minor/README.md) oracle (which
recomputes allele frequencies and both signed conventions independently from the
original-ALT dosages, QCs that the pipeline selects the correct minor allele,
proves `dprime_signed` stays original-ALT-referenced even on a minor-encoded
converted dataset, and shows the two signed gates **diverge** on ALT-major
loci). The per-locus minor/ALT sign convention is additionally unit-tested in
`crates/empiroar-ld/tests` and `crates/empiroar-core/tests`.

## Prerequisites

- PLINK 2.0 at `tools/bin/plink2` (bundled), or set `PLINK2=/path/to/plink2`.
- The empiroar CLI at `target/debug/empiroar`
  (`cargo build -p empiroar-cli`; `ld` is a default feature), or set `EMPIROAR_BIN`.

Both are auto-discovered; the tests `skip` (not fail) if either is missing.

## Run

```bash
uv run --no-project --with numpy --with pyarrow --with pytest \
  pytest tests/end_to_end_tests/ld_window_or_filter/tests -q
```
