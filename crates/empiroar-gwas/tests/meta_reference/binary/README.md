# PLINK 1.9 IVW reference fixture (binary)

Inputs and observed output of PLINK 1.9 `--meta-analysis + report-all`
without `+ qt`. Consumed by `src/meta/plink_oracle_binary_tests.rs`.

## Files

| File | Contents |
| --- | --- |
| `cohort1.assoc.logistic` .. `cohort6.assoc.logistic` | `CHR SNP BP A1 A2 TEST NMISS OR SE L95 U95 STAT P` |
| `plink.meta` | PLINK's report (`CHR BP SNP A1 A2 N P P(R) OR OR(R) Q I`) |
| `manifest.json` | PLINK version, seed, case classes, the command and the `logscale` cross-check |

There are 106 variants, over the quantitative fixture's drawn classes at a
log-OR scale. The constructed tie and near-tie cases are quantitative only;
the probe's `tie_window` check covers the tie rule for `OR`.

## Inputs

Without `+ qt`, PLINK reads `OR` and prints `OR` / `OR(R)`.
`MetaContribution` has no odds-ratio field; its `beta` is the log-OR.

Each `OR` is the exact decimal of a double `D` whose glibc `log(D)` is an
`f32`-exact dyadic rational. PLINK links that same `libm.so.6`, so `ln` of
the text is bit for bit the log-OR both tools pool. The generator checks
this: PLINK's output on these ORs is byte-identical to `+ logscale` on the
log-ORs written as `BETA`. The oracle asserts that `ln(OR)` is exact in `f32`
for every row. `SE` is the exact decimal of an `f32`.

## Gates

Tier 2 only. Every field must print as PLINK printed it: `OR = exp(beta)`,
`OR(R) = exp(beta_RE)`, `P`, `P(R)`, `Q`, `I` and `N`.

There is no Tier 3. Reading back PLINK's doubles scales every input by
`2^60`, which an odds ratio cannot express: `OR^(2^60)` overflows, and
shifting log-ORs is not exact. Binary pooling is the `+ qt` arithmetic on
`ln(OR)`, which the quantitative Tier 3 covers.

Regenerate with
`uv run tests/meta_reference_oracle/refresh_plink_reference.py`, which writes
both fixtures.
