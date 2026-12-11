# meta replay A/B benchmark

Wall time and peak RSS of `empiroar meta` (GWAS replay into `IVW_FE` and
`IVW_RE_DL`), a baseline binary against a new one, on one synthetic GWAS
results tree. Written for the DerSimonian-Laird `c` estimator, reusable
for any change to the meta path. Not part of CI.

## What it does

1. Synthesizes a quantitative-trait GWAS Hive tree under `--workdir`
   (default 1M variants x 10 cohorts over 4 chromosomes, 10% of cohort rows
   missing, seeded). 1% of variants get a dominant first cohort (SE 1e2..1e4
   times smaller, weights 1e4..1e8 apart): the rows where the two `c`
   evaluations can round differently. The tree is cached and rebuilt only when
   the spec changes. The schema and run-metadata sidecar come from the
   [`meta_reference_oracle`](../../../meta_reference_oracle/README.md) package,
   imported rather than copied.
2. For each method, runs each binary once as a warmup, then `--runs` pairs
   (default 7) in ABBA order: baseline then new on odd pairs, new then
   baseline on even ones, so a drift within the invocation does not favour
   either arm. Wall time is measured around the child; peak RSS is that
   child's `ru_maxrss` from `os.wait4`.
3. Verifies the two binaries' outputs: identical row counts and variant sets;
   `IVW_FE` meta columns bit-identical; for `IVW_RE_DL`, `meta_q`, `meta_i2`,
   `n_studies`, `direction` and `cohorts_included` bit-identical, and the count
   of rows whose effect columns differ plus the largest relative difference.
4. Prints per-arm median, min and max wall, spread `(max - min) / median`
   and median peak RSS, then for each method the median of the per-pair
   deltas `(new - baseline) / baseline` with their min..max range.

## Reading the timing verdict

A delta is reported as `new slower` or `new faster` only when every paired
delta has the same sign, i.e. the min..max range excludes 0. With no real
difference each pair's sign is a coin flip, so all `n` agreeing has
probability `2^(1 - n)` (a two-sided sign test; 0.016 at the default 7
pairs, printed next to the verdict). Otherwise the verdict is `not resolved`:
the harness could not tell the binaries apart, whatever the median says.
A direction needs `p <= 0.05`, i.e. at least 6 pairs; with fewer the verdict
is `not resolved (too few pairs)` even when every sign agrees.
An arm whose spread exceeds `--max-spread` makes the method `inconclusive`
regardless.

Exit codes: `0` measured and verified (a timing may still be `not
resolved`); `1` an output check failed or a run failed; `2` inconclusive.

Replay wall time is dominated by parquet I/O, so on a cloud VM this harness
may stay `inconclusive` even when idle. For a change to the pooling arithmetic
alone, time the aggregators in-process with the ignored
`meta::aggregate_throughput_tests`, built in release on each ref:

```bash
cargo test --release -j 4 -p empiroar-gwas --lib meta::aggregate_throughput_tests -- --ignored --nocapture
```

A delta of about 2% or less between two builds can be a code-layout effect
(function and loop alignment moves with unrelated changes) rather than the
change under test. Before attributing one, diff the codegen of the hot
functions, or pin function alignment on both arms, e.g.
`RUSTFLAGS='-C llvm-args=-align-all-functions=6'` (64-byte), and re-measure.

## Usage

Build the two release binaries one after the other (MKL linking is memory
hungry; keep `-j` modest on shared hosts):

```bash
git worktree add /tmp/meta-base <baseline-ref>
(cd /tmp/meta-base && CARGO_TARGET_DIR=/tmp/target-base cargo build --release -j 4)
CARGO_TARGET_DIR=/tmp/target-new cargo build --release -j 4
```

Then, from the repo root:

```bash
uv run tests/end_to_end_tests/benchmarks/meta/bench_meta.py \
    --baseline /tmp/target-base/release/empiroar \
    --new /tmp/target-new/release/empiroar
```

Smoke run (seconds; spread gate relaxed because sub-second runs are noisy):

```bash
uv run tests/end_to_end_tests/benchmarks/meta/bench_meta.py \
    --baseline ... --new ... --workdir /tmp/empiroar/meta_bench_smoke \
    --n-variants 20000 --runs 3 --max-spread 1.0
```

## Key options

| Option | Default | Meaning |
|--------|---------|---------|
| `--runs` | 7 | Timed baseline/new pairs per method, after one warmup each |
| `--n-variants` | 1000000 | Variants in the tree (split evenly across chromosomes) |
| `--n-cohorts` | 10 | Cohorts (`sample_set_id` partitions) |
| `--n-chroms` | 4 | Chromosomes |
| `--seed` | 20261016 | Synthesis seed |
| `--dominant-fraction` | 0.01 | Fraction of variants with a dominant first cohort |
| `--missing-fraction` | 0.1 | Fraction of (cohort, variant) rows left out |
| `--max-spread` | 0.10 | Per-arm `(max - min) / median` above which the result is inconclusive |
| `--method` | both | Repeatable; restrict to `IVW_FE` or `IVW_RE_DL` |
| `--workdir` | `/tmp/empiroar/meta_bench` | Tree cache and run outputs |

Recorded measurements: [RESULTS.md](RESULTS.md).
