# Meta-analysis references

This directory holds four scripts:

| Script | Writes or checks | Consumer |
| --- | --- | --- |
| `refresh_mp_reference.py` | 50-digit reference, `meta_reference/mp/expected.json` (Tier 1) | `src/meta/mp_reference_tests.rs` |
| `refresh_plink_reference.py` | PLINK 1.9 fixtures under `meta_reference/` and `meta_reference/binary/` (Tiers 2 and 3) | `src/meta/plink_oracle_tests.rs`, `src/meta/plink_oracle_binary_tests.rs` |
| `measure_plink_meta_precision.py` | nothing; asserts the PLINK behaviour Tiers 2 and 3 rely on | run by hand before trusting a PLINK build |
| `run_oracle.py` | nothing; drives `empiroar meta` end to end against both references | run by hand; see [below](#end-to-end-cli-oracle) |

`plink_meta.py` is the shared PLINK plumbing. The PLINK scripts are covered
[below](#plink-19-fixtures). The first three are stand-alone PEP 723 scripts
(their paths are recorded in the checked-in fixtures); `run_oracle.py` uses
the `meta_oracle/` package beside it and imports the generators rather than
copying their formulas.

## Multiprecision reference

`refresh_mp_reference.py` writes
[`crates/empiroar-gwas/tests/meta_reference/mp/expected.json`](../../crates/empiroar-gwas/tests/meta_reference/mp/expected.json),
a 50-digit reference for the inverse-variance-weighted meta aggregators. The
consumer is `crates/empiroar-gwas/src/meta/mp_reference_tests.rs`. It sends
each case's per-cohort inputs through the `f64` stages in `meta/aggregator.rs`
and through the written `f32` rows. Every output must sit inside a
forward-error bound derived for that case.

The bounds include two library-accuracy budgets that are measured, not
derived:

- `ERFC_BUDGET = 16 EPS` covers `libm::erfc`;
- `GAMMA_UR_BUDGET = 2e-13` covers `statrs` `gamma_ur`, whose worst
  measured error is `8.04e-14`, of which `4.59e-14` lies beyond the
  argument's conditioning.

The precision report prints both measured values, so a library change that
eats the headroom shows up there.

## What this is for, and what it is not

The PLINK 1.9 fixtures check against what PLINK printed and against PLINK's
own doubles. A PLINK double is just another evaluation with its own rounding
error. This reference is the exact value both are measured against. It never
runs PLINK.

## Licensing

The formulas come only from the published papers:

- standard inverse-variance weighting for the fixed effect;
- Cochran (1954) for `Q`;
- DerSimonian and Laird (1986) for `c` and `tau2`;
- Higgins and Thompson (2002) for `I2`.

The generator docstring and the `formulas` header in `expected.json` state
each formula. No PLINK source was read or consulted to write either file.

## How the reference is exact

Every per-cohort beta and SE is a dyadic rational `n * 2^e` with
`|n| <= 2^20`. Such a value is exact in `f32`, in `f64` and as a finite
decimal string, so the Rust side reads the same number the generator used.
The generator computes these with `fractions.Fraction`, so they carry no
rounding error at all:

- sums;
- pooled betas;
- `Q`;
- DerSimonian-Laird `c`;
- `tau2`;
- `I2`.

Three functions go through mpmath at `mp.dps = 50`: `sqrt`, `erfc`, and
`gammainc(..., regularized=True)`. Each value is written with 30 significant
digits. mpmath is pinned to `1.3.0` in the PEP 723 header, and that version
is also recorded in the JSON header.

## Case classes

Every class is generated at both a quantitative-trait scale and a log-OR
scale:

| class | what it exercises |
| --- | --- |
| `single_study` | `k = 1`: no heterogeneity, `tau2 = 0`, random effects identical to fixed effect |
| `random` | `k` in {2, 3, 10, 50}, unconstrained |
| `homogeneous` | `Q <= 0.9 df`, so `tau2` truncates to 0 |
| `heterogeneous` | `Q >= 2 df` and `tau2 > 0` |
| `heterogeneity_deep_tail` | `q_p` near `1e-20`, `1e-100` and `1e-250` |
| (no class of its own) | `q_p` below `P_FLOOR`, which some `heterogeneous` and `se_spread` cases reach; the fixture-coverage test asserts at least one such case exists |
| `se_spread` | SE ratios up to `1e6` (`W / c` up to about `1e10`), where the textbook DerSimonian-Laird `c = W - sum(w^2)/W` would cancel; `dl_c` in `aggregator.rs` evaluates it without cancellation |
| `identical_betas` | `Q = 0` exactly |
| `zero_beta` | pooled beta exactly 0 |
| `extreme_z` | fixed-effect `p` near `3e-300` |
| `p_below_floor` | reference `p` below `P_FLOOR`; output must equal `P_FLOOR` |
| `near_cancel` | opposite-sign cohorts whose weighted sum cancels to `1e-3` to `1e-5` of its magnitude |

The generator rejects any case whose reference `p` falls in
`[1e-310, 1e-300)`. That band sits between the relative-p gate and the
floor gate.

## Regenerating

```bash
uv run tests/meta_reference_oracle/refresh_mp_reference.py          # rewrite expected.json
uv run tests/meta_reference_oracle/refresh_mp_reference.py --check  # fail if stale
```

Output is deterministic: a fixed seed, no timestamps, and stable key order.
Two runs produce byte-identical files. After regenerating, run
`cargo test -p empiroar-gwas --lib meta::aggregator::mp_reference_tests -- --nocapture`.
That checks the gates and prints the precision report. A new
`expected.json` (or a change to `Bounds::for_case`) also changes the
per-case bounds golden `mp/bounds.json`; rewrite it with
`EMPIROAR_UPDATE_MP_BOUNDS_GOLDEN=1 cargo test -p empiroar-gwas --lib meta::aggregator::mp_reference_tests::bounds_match_the_golden_file`.

## PLINK 1.9 fixtures

`refresh_plink_reference.py` builds dyadic-input cohorts with the case
builders of `refresh_mp_reference.py` and runs PLINK 1.9 `--meta-analysis` on
them. It writes the files described in
[`meta_reference/README.md`](../../crates/empiroar-gwas/tests/meta_reference/README.md)
and [`meta_reference/binary/README.md`](../../crates/empiroar-gwas/tests/meta_reference/binary/README.md).
Each regeneration makes six PLINK runs:

- plain `+ qt report-all` (Tier 2);
- inputs scaled by `2^60`, then again by `2^64` as a cross-check;
- `2^60` with a probe cohort (Tier 3);
- the binary OR run, and `+ logscale` on the same log-ORs, which must be
  byte-identical to it.

Before writing anything, the generator asserts that:

- the two readback scales agree;
- `N`, `P`, `P(R)`, `Q` and `I` do not change under scaling;
- PLINK's fixed effect equals `sum(b*w) * (1/sum w)` bit for bit (for
  `k = 1`, the input beta);
- every printed `BETA` and `BETA(R)` is consistent with PLINK's read-back
  double under the tie rule, and the two `near_tie` variants (pooled `4e-14`
  from a midpoint) print half-even as `0.0312` and `-0.0000`. The Rust tests
  check the same pairs with `fixed4_accepts`.

```bash
uv run tests/meta_reference_oracle/measure_plink_meta_precision.py [--plink PATH] [--allow-skip]
uv run tests/meta_reference_oracle/refresh_plink_reference.py [--plink PATH]
uv run tests/meta_reference_oracle/refresh_plink_reference.py --check
cargo test -p empiroar-gwas --lib meta::plink_oracle -- --nocapture
```

PLINK is resolved from `--plink`, then `PLINK_BIN`, then `plink1.9` or `plink`
on `PATH`. A missing binary is a failure unless `--allow-skip` is passed.

`measure_plink_meta_precision.py` runs small, named checks on inputs it
constructs:

| check | asserts |
| --- | --- |
| `output_format` | column formats (`%.4f`, `%.2f`, `%.4g`), widths, `NA`, `-0.0000` |
| `double_parse` | input text is read as the correctly rounded double |
| `readback` | `2^60` and `2^64` readbacks agree; scaling leaves the other columns unchanged; fixed-effect evaluation order |
| `tie_window` | `4e-14 * 10^(d-1)` from a 5th-decimal midpoint prints the midpoint rounded half-even, `1e-13 * 10^(d-1)` from it prints correctly rounded, and from `1e5` the print is correctly rounded, for `BETA` and `OR`; offsets in between were not probed |
| `p_formula` | `P` and `P(R)` are `%.4g` of `erfc(\|z\|/sqrt 2)` with the exact pooled `z`, over a single-cohort `z` sweep and heterogeneous (`tau2 > 0`) variants |
| `p_underflow` | `P` is printed into the subnormal range, and is `0` from `z = 37.65` |
| `probe_se` | the probe recovers `sum(w)` within its derived bound |
| `binary_ln_or` | log-exact `OR` input equals `+ logscale` byte for byte |

The Rust printer emulation (`src/meta/plink_oracle_support.rs`) implements
exactly these rules. Tier 2 accepts the half-even form only inside the tie
window. Where PLINK prints `P` below `P_FLOOR`, ours must be exactly
`P_FLOOR`; the report counts those cells separately.

Tier 3 gates every comparison against PLINK's double within the sum of both
sides' forward-error bounds (`src/meta/precision_bounds.rs`). PLINK's
random-effects doubles are bounded as if its DerSimonian-Laird `c` were the
textbook `W - sum(w^2)/W`, whose error grows with `W / c`; its observed
doubles are consistent with that form, which is checked against the exact
values. empiroar's random-effects beta must be within the
cancellation-free bound of the exact value on every row. On the high-`W/c`
`se_spread` rows, where PLINK needs the naive-`c` allowance, the two
therefore differ by PLINK's own error, with empiroar the closer to exact.
A fixture-coverage guard requires at least five such rows, so a regenerated
fixture cannot leave that gate untested. The random-effects SE
is checked against the interval PLINK's 4-digit `P(R)` admits, a sanity
check at about `1e-3` relative rather than a precision gate.

No PLINK source was read. Every rule here is observed output of the released
binary on inputs these scripts construct.

## End-to-end CLI oracle

The tiers above check the pooling code inside the crate. `run_oracle.py`
checks what the released CLI writes: it synthesizes a GWAS results tree,
runs `empiroar meta` on it through `subprocess`, reads the written Parquet,
and compares every row against the 50-digit reference (Tier 1) and against
PLINK 1.9 `--meta-analysis` run on the same inputs (Tier 2).

```bash
cd tests/meta_reference_oracle
uv run run_oracle.py                                  # build the debug CLI, run every case
uv run run_oracle.py --empiroar PATH --plink PATH     # explicit binaries
uv run run_oracle.py --case re_dl --workdir /tmp/mo   # one case, keep the workspace
```

Without `--empiroar` the debug CLI is built with `cargo build -p empiroar-cli`
and taken from `$CARGO_TARGET_DIR/debug` (default `target/debug`). PLINK is
resolved like the scripts above.

### Fixture

`meta_oracle/fixture.py` draws each variant from the case builders of
`refresh_mp_reference.py`, so every per-cohort beta and SE is exact in
`f32` (the GWAS column type), in `f64` and as a decimal. Five cohorts, two
chromosomes, one quantitative phenotype (`LinearRegression` rows) and one
binary phenotype (`ScoreTest` / `LogisticRegression` rows, whose SE is the
stored SE). Classes: `single_study`, `random` and `heterogeneous` for every
`k` in 2..5, `homogeneous`, `se_spread` (SE ratios 10, 30, `1e3`, `1e4`,
`1e5` and `1e6`, where the textbook DerSimonian-Laird `c` would cancel),
`dominant_weight` (identical betas, one SE `2^-30` times the others, so
weights `2^60` apart: `W - sum(w^2)/W` rounds to 0 in `double`, and the
random-effects row must still be written, equal to the fixed effect),
`heterogeneity_deep_tail`, `identical_betas`, `zero_beta`, `extreme_z`
(`p` near `1e-100` and `1e-250`), `p_subnormal` and `p_zero` (PLINK prints a
subnormal or `0`; ours is floored), `near_cancel`, and two gate classes:
`below_min_cohorts` (one pooled cohort) and `excluded_only` (no pooled
cohort).

About 40% of variants carry one more cohort row that replay must not pool,
each labelled with the reason (`CohortRow.excluded`):

| trait | row | sidecar counter |
| --- | --- | --- |
| qt | null `p_value` | `n_dropped_null_headline` |
| qt | null `beta` | none |
| qt / binary | null `standard_error` | `n_dropped_no_usable_se` |
| binary | `firth_null_model_unavailable` on a `ScoreTest` row (terminal) | `n_dropped_null_headline` |
| binary | unrecognized `error_kind` | `n_dropped_null_headline` |

Every row carries its variant's `effect_allele`, so the oracle requires
`n_dropped_no_allele` and `n_allele_mismatch` to be 0.

Some binary rows carry `spa_correction_failed` on `ScoreTest` with a finite
headline. Meta pools that finite headline. A null headline is
`n_dropped_null_headline`; the fixture does not plant that row. GWAS writes
the null when the failed SPA score p is below `--spa-pthresh`. Firth and
Fisher rows, whose meta SE is derived
from `chi_square` rather than stored, are not in the fixture.

`meta_oracle/gwas_tree.py` writes the tree as `empiroar gwas` lays it out
(`sample_set_id=*/phenotype_id=*/chrom=*/data.parquet`, the physical schema
of `gwas_physical_schema()`), plus one `metadata/gwas_run__<run_id>.jsonl`
per trait. Each sidecar is the checked-in Rust-written GWAS run-metadata
fixture with the run-specific fields replaced. Replay does not read that
sidecar. Cohort order is `--cohorts`, or the sorted partition names when
the flag is omitted. The subset cases pass `--cohorts` because the declared
order is not alphabetical.

### Cases

| case | flags |
| --- | --- |
| `fe` | `--meta-method IVW_FE` |
| `re_dl` | `--meta-method IVW_RE_DL` |
| `fe_subset_min3` | `IVW_FE --cohorts AMR,SAS,EUR,AFR --min-cohorts 3` |
| `re_dl_subset_min3` | `IVW_RE_DL --cohorts AMR,SAS,EUR,AFR --min-cohorts 3` |

The subset is out of declaration order, so `direction` and
`cohorts_included` must follow `--cohorts`. The CLI refuses
`--min-cohorts` below 1.

### Tier 1: 50-digit reference

For every variant the fixture says reaches the gate, `refresh_mp_reference.evaluate`
runs on the pooled rows in resolver order:

- `meta_beta`, `meta_se`, `meta_z` within 1 `f32` ULP of the correctly
  rounded reference (an absolute bound at a zero reference);
- `meta_p_value`, `meta_q`, `meta_i2` within the in-crate bounds, mirrored
  in `meta_oracle/bounds.py` with a pointer to each Rust function; a
  reference below `P_FLOOR` requires exactly `P_FLOOR`. Before any case
  runs, `bounds.check_golden` evaluates the mirror on every case of
  `mp/expected.json` and compares it to `mp/bounds.json`, which the Rust
  test `bounds_match_the_golden_file` keeps equal to `Bounds::for_case`; a
  disagreement is a FAIL line;
- `n_studies`, `direction`, `cohorts_included`, `regression_types`,
  `consistent_test_type`, `meta_mcc`, `meta_mac` and the `n_*_total` sums
  exactly;
- the written row set exactly (no row below the gate, none missing), and the
  meta sidecar's `cohorts` and drop/skip/heterogeneity counters.

### Tier 2: PLINK 1.9

Each case's cohorts become `.assoc` files holding the same values as exact
decimals, in the case's cohort order. The quantitative phenotype runs
`+ qt report-all`; the binary one puts `ln(OR)` in the BETA column and runs
`+ logscale report-all` (byte-identical to OR input, see `binary_ln_or`).
Every printed field must equal the written value formatted per
`plink_meta.py` (`%.4f` BETA/OR under the tie rule, `%.4g` P, `%.4f` Q,
`%.2f` I); `N` must equal `n_studies`; rows PLINK pools from fewer cohorts
than the gate must be absent from our output. Counted, accepted divergences:

- `p_floor_907`: PLINK prints P below `P_FLOOR` (subnormal or `0`); ours must
  be exactly `P_FLOOR`;
- `tie`: PLINK printed the half-even form of a midpoint within the tie window;
- `print_straddle`: PLINK's text is the print of a value inside the window
  the written value is gated to (Tier 1 bound, plus 2 `f32` ULPs for the
  narrowed effect columns).

PLINK matches variants by SNP name and flips swapped A1/A2; replay matches
the literal `genetic_entity_id`. The fixture uses one allele orientation per
variant, so the two agree here by construction.

### Skip semantics and exit codes

An explicit `--plink` or `PLINK_BIN` that does not resolve, or any PLINK
binary that is not 1.9, is a hard error. When no PLINK is found on `PATH`,
every Tier 2 check is SKIPPED and Tier 1 still runs, but a skip is not a
pass: the run exits 2 unless `--allow-skip` is given. Otherwise the exit code
is 1 on any FAIL and 0 when everything compared passed.

Each run clears `gwas/` and the per-case directories under `--workdir`
before writing, so a kept workspace can be reused.
