# LOCO cohort oracle

Owned by W-cohort. W-qt-loco calls `plant.py`, `project_plink.py`, and
`project_regenie.py` and does not edit them. W-qt-loco owns
`expected_qt_effects.json` and `expected_loco.json`. This directory does not
write those files.

## What is checked in

`fixtures/cohort.roar` and `fixtures/planted_cohort.json` are the CI inputs
for the Rust LOCO oracles (`crates/empiroar-wgr/tests/wgr/loco_oracle.rs` and
`crates/empiroar-gwas/tests/qt_regenie_oracle.rs`). The ROAR starts as the
simulation-written dataset, including `encoded_allele_is_alt` in the parquet.
`refresh_expected.py` writes the retained one-site missingness mask onto a
copy of the work ROAR, refuses the copy when its decoded dosages do not hash
to the matrix REGENIE and PLINK just saw, and installs the hashed copy at
`fixtures/cohort.roar`. The JSON files and that ROAR are one snapshot.
The planted JSON carries `dosage_sha256`, sample ids, quantitative and binary
phenotypes, and the covariate. CI reads those files. CI does not call Python,
does not import `empiroar.simulation`, and does not re-plant. A missing
fixture fails the Rust test. It is not a skip.

`fixtures/cohort.trees` is a 5,200-diploid, two-chromosome JC69 tree sequence.
The author draws a few hundred biallelic sites and keeps 12 per chromosome
(24 total), so each chromosome is longer than the block size. One site is
overwritten with a planted ALT dosage. `fixtures/cohort.trees.causal_pos`
is that site's position. CI reads the tree. CI does not re-author it and
does not import msprime.

Phenotypes are not in the tree and not in the simulation crate. `plant.py`
plants them on a dosage matrix:

- quantitative: `y = intercept + beta * g_alt + covariate_effect * covariate + noise`
- binary: logistic draw on the same dosages, prevalence away from 0.5

`planted_beta` is the slope that was added. `planted_log_or` is the coefficient
of the binary draw. Neither is an expected MLE. The realised case count is on
the cohort object.

`BLOCK_SIZE` in `constants.py` is 10. Both later tools are told that number
(`--bsize` / `--block-size`). It is smaller than the variant count on each
chromosome. It is not 1000.

`N_SAMPLES` is 5,200. That is above REGENIE's binary step-1 threshold of
5,000, where REGENIE forces leave-one-out and ignores `--cv`. Empiroar stays
on 5-fold either way, so a smaller cohort compares two different procedures.

## Refresh

msprime is imported only inside `author_trees.py`. It is not a package
dependency and it is not in `uv.lock`. A missing import exits non-zero.

```
pip install msprime
python tests/loco_oracle/author_trees.py
```

`genotype_source.py` calls `empiroar.simulation.simulate_cohort_to_roar`. A
missing simulation extension exits non-zero. It does not skip. The planter
unit test does not import that module and does not need the extension.

```
python tests/loco_oracle/refresh.py --work /tmp/loco-oracle-refresh
```

The manifest written under `--work` records the realised site count, the
swapped variant ids, and the one missing site. It is not a checked-in
snapshot. `expected_qt_effects.json` and `expected_loco.json` are not
written here.

`fixtures/missingness/` is a second snapshot. Its tree is 25,000 diploids,
authored by `author_trees.py --samples 25000` into
`fixtures/missingness/cohort.trees`. It is not `fixtures/cohort.trees`.
`refresh_missingness.py` plants genotype and phenotype missingness on that
tree and writes that directory only. It does not rewrite `fixtures/cohort.roar` or
`fixtures/planted_cohort.json`. The two dosage hashes differ. CI reads the
second snapshot the same way: no REGENIE, no simulation import, and a missing
file fails the test.

The WGR comparison is REGENIE's default above 5,000 analyzed samples, which
is 5-fold CV. Every masked site keeps more than 5,000 called genotypes, and
qt1 and bt1 are planted above that line. At or below it a
binary step 1 forces leave-one-out, ignores `--cv`, and writes a four-digit
offset. Empiroar stays on 5-fold either way, so that offset is a different
procedure. The refresh refuses a step-1 log that says LOOCV, and it refuses
a qt1 or bt1 log that does not record 5 CV folds. qt2 may sit below the line.
It is not a WGR comparison.

Both programs mean-impute a missing genotype and write `n_samples` as the
called count. The refresh records three remaining differences, none of which
is the missing-genotype fit: the quantitative full-model SE versus REGENIE's
null score SE, the Firth likelihood-ratio SE versus REGENIE's curvature SE
(beta relative 0.0014), and the SPA tail underflow on the causal site. The
0.001 gate is not loosened. The CI comparison asserts N on every site and the unmasked score beta
and SE within 0.001 relative, for quantitative, Firth, and SPA. No unmasked site crosses the
Firth or SPA p threshold, so those runs compare the score beta where the correction does not
fire. On the causal site the SPA correction does fire, and that row is asserted:
SPA, `p_value` at the 1e-308 floor, and the pinned `neg_log10_p_value`. The GWAS
sample set omits `tsk_013851` and `tsk_009156`. Their binary LOCO offsets
are 729 to 854, which pins the logistic null. WGR keeps them and gates
qt1 and bt1 at `|b - 1| <= 0.001`.

`tests/loco_oracle/refresh_expected.py` rewrites the expected JSON. If the
dosage hash changes, `fixtures/cohort.roar` and `fixtures/planted_cohort.json`
must be regenerated with the same planter (`noise_scale=0.25`) and checked in
together with the expected files. The Rust tests compare
`planted_cohort.json` `dosage_sha256` to the expected files and fail on a
mismatch. CI does not call Python.

`--author` rewrites the tree first. Without it, a missing tree is still a
non-zero exit.

There is no `--allow-missing-tools`. A missing msprime, a missing simulation
extension, or a later missing PLINK or REGENIE is a non-zero exit. This
stream's projectors write file layouts and do not invoke either binary. The
stream that invokes them must exit non-zero when the binary is absent, and
must not write a partial snapshot.

## Planter test

Does not import empiroar GWAS or WGR. Does not call `execute_gwas_analysis`.
Does not require msprime or REGENIE.

```
python -m pytest tests/loco_oracle/test_planter.py
```

## Reference swap

The simulation reference pass swaps a site when `encoded_allele_is_alt` is
false (`alt_major_fraction` 0.25; the checked-in refresh saw 7 of 24). The
projectors record that label. They do not edit dosages and they do not invert
BIM to invent a swap. If a future refresh reports zero swaps, the layout JSON
records `reference_swap_produced: false`.
