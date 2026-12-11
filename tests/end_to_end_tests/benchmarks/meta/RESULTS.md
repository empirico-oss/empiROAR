# meta replay A/B results

## 2026-10-16, DerSimonian-Laird c estimator

Baseline: textbook `c = W - sum(w^2)/W`, Cochran's Q computed twice. New:
cancellation-free `c` from prefix and suffix sums, Q computed once over the
pooled studies. Both built with `cargo build --release -j 4`, rustc 1.89.0,
on an 8-vCPU Intel Xeon cloud VM (Linux 6.12).

### Aggregator throughput (in-process)

`meta::aggregate_throughput_tests`: `aggregate` alone over 200000 variants
x 10 cohorts (1 in 50 with a dominant cohort), 7 repeats after a warmup,
the same test file on both refs, built with
`cargo test --release -j 4 -p empiroar-gwas --lib --no-run`, run interleaved
three times. 1/5/15-minute load average 1.37 2.63 2.22 at start,
1.24 2.56 2.20 at end.

| round | arm | IVW_FE median ns/variant | IVW_FE min | IVW_RE_DL median ns/variant | IVW_RE_DL min |
|---|---|---|---|---|---|
| 1 | baseline | 370.3 | 367.9 | 397.8 | 397.1 |
| 1 | new | 374.0 | 369.9 | 398.1 | 396.5 |
| 2 | baseline | 369.5 | 367.4 | 399.7 | 399.0 |
| 2 | new | 373.5 | 370.2 | 398.1 | 396.1 |
| 3 | baseline | 368.8 | 367.7 | 399.8 | 398.6 |
| 3 | new | 376.0 | 372.0 | 398.4 | 396.5 |

`IVW_RE_DL` is unchanged: every new median lies inside the baseline range.
`IVW_FE` is about 1.2% slower in every round (+4 to +7 ns per variant), but
the new fixed-effect kernel does less work per study (it reads Q's inputs
from the already-built `StudyStat` buffer instead of re-converting and
re-dividing each contribution). Codegen showed the unchanged `build_result`
byte-identical but placed at a different 64-byte alignment, and a
same-binary A/B of the two kernels measured the new one faster (46.7 vs
51.3 ns per variant, 12 runs, bit-identical outputs). The residual tracks
code placement, not the change; see the code-layout note in the README.

### Replay, paired harness (`bench_meta.py --runs 9`)

Default tree: 1M variants x 10 cohorts over 4 chromosomes, seed 20261016,
10048 variants planted with a dominant cohort. Load average at start
0.39 1.06 1.11, at end 1.51 1.26 1.18. Exit 2.

| method | arm | runs | median wall (s) | min wall (s) | max wall (s) | spread (max-min)/median | median peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| IVW_FE | baseline | 9 | 8.821 | 8.109 | 9.923 | 20.6% | 902 |
| IVW_FE | new | 9 | 9.287 | 8.276 | 9.846 | 16.9% | 925 |
| IVW_RE_DL | baseline | 9 | 8.680 | 7.901 | 10.079 | 25.1% | 929 |
| IVW_RE_DL | new | 9 | 8.602 | 7.803 | 9.572 | 20.6% | 902 |

| method | median paired wall delta | paired delta min .. max | median peak RSS delta | timing | rows (base / new) | rows differing | f32 columns differing | max rel diff | output check |
|---|---|---|---|---|---|---|---|---|---|
| IVW_FE | -0.8% | -5.7% .. +13.9% | +2.6% | inconclusive (spread above 10%) | 1000000 / 1000000 | 0 | 0 (0 unplanted) | 0.00e+00 | ok |
| IVW_RE_DL | -0.2% | -12.6% .. +17.0% | -2.9% | inconclusive (spread above 10%) | 1000000 / 1000000 | 296138 | 20 (0 unplanted) | 4.78e-07 | ok |

Replay wall time on this VM varied too much (spreads 16.9% to 25.1%) to
resolve a difference; the in-process test is the timing result. The output
checks are:
- `IVW_FE` is bit-identical.
- `IVW_RE_DL` differs on 296138 rows. A written f32 column (`meta_beta`,
  `meta_se`, `meta_z`) differs on 20 of them, all planted dominant-weight
  variants, max relative difference 4.78e-07; the other rows differ only in
  rounding of the f64 `meta_p_value`.
- Heterogeneity, `n_studies`, `direction` and cohorts are identical for both
  methods.
