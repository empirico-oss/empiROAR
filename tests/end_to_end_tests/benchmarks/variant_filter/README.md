# variant-filter throughput benchmark

Synthetic, self-contained throughput benchmark for `empiroar variant-filter`.
It reproduces a reported workload shape: an
overwhelmingly rare MAF spectrum where a MAF threshold rejects the large
majority of variants after they are decoded. It measures how the decode-ahead
pipeline scales across a thread sweep.

## What it does

1. Generates a synthetic PLINK 1 fixture (`.bed/.bim/.fam`) whose MAF spectrum is
   dominated by rare variants (`--rare-fraction`, default 0.81), so most rows are
   rejected by `--min-maf` — exactly the path that pays the full decode cost.
2. Converts the fixture to a `.roar` dataset once (`empiroar convert --from plink`).
3. Runs `empiroar variant-filter` with `--resource-profile` across a sweep of
   thread counts (`--threads 1,4,8,16`), each writing a fresh output dataset.
4. Reports wall time, throughput (variants/s), speedup vs the single-thread
   baseline, and mean/max CPU utilisation (from the run's resource profile), and
   writes `report.txt` into the work dir.

Sustained multi-core CPU utilisation and a super-linear-vs-serial speedup during
the decode phase are the signals that the pipelined decode is effective.

## Usage

Build a minimal CLI once (no MKL/BLAS needed for convert + variant-filter):

```bash
cargo build -p empiroar-cli --no-default-features --features convert,variant-filter --release
```

Then run the sweep, pointing `--empiroar-bin` at the built binary:

```bash
cd tests/end_to_end_tests/benchmarks/variant_filter
uv run python -m variant_filter_bench \
    --empiroar-bin ../../../../target/release/empiroar \
    --n-variants 2000000 --n-samples 5000 \
    --threads 1,4,8,16
```

Smaller smoke run (finishes in seconds):

```bash
uv run python -m variant_filter_bench \
    --empiroar-bin ../../../../target/release/empiroar \
    --n-variants 20000 --n-samples 500 --threads 1,4
```

If `--empiroar-bin` is omitted it defaults to
`cargo run -p empiroar-cli --no-default-features --features convert,variant-filter --release --`,
which is convenient but adds cargo's up-front check to every invocation.

## Key options

| Option | Default | Meaning |
|--------|---------|---------|
| `--n-variants` | 200000 | Variants in the fixture |
| `--n-samples` | 2000 | Samples in the fixture |
| `--rare-fraction` | 0.81 | Fraction of variants below `--min-maf` (rejected) |
| `--min-maf` | 0.01 | MAF threshold applied by the filter |
| `--max-missing` | 0.05 | Max missingness applied by the filter |
| `--min-hwe` | (off) | Optional HWE p-value threshold |
| `--threads` | `1,4,8` | Comma-separated thread counts to sweep |
| `--work-dir` | `/tmp/empiroar/variant_filter_bench` | Scratch + outputs |

This benchmark is not part of CI; it is a local performance regression check.
