# variant-filter A/B results

Measures the decode/filter/write pipelined build against its predecessor. Both the
OLD (`3b692f72`, unpipelined) and NEW (`ef9fca87`, pipelined) binaries filter the
**same** `input.roar` (converted once), so the delta isolates the filter path.

## Method

- Binaries: `cargo build -p empiroar-cli --no-default-features --features convert,variant-filter --release`
  built from the two commits; A/B driver reuses the benchmark helpers and runs
  `variant-filter` at each thread count with `--resource-profile`.
- Fixture: synthetic PLINK1, rare-dominated MAF spectrum (~81% MAF-rejected),
  `--min-maf 0.01 --max-missing 0.05`, `--rows-per-batch 1000 --batches-per-file 10`.
- `cpu_mean_pct` is percent of a single core (100% = one core fully busy).
- Machine: Apple M1 Max, 10 physical / 10 logical cores, macOS 15.7.9,
  rustc 1.93.1. Small in-memory fixtures, warm page cache.

## Config A — 500k variants x 10k samples (write/IO-bound)

```
threads  old_wall_s  new_wall_s     old_v/s     new_v/s   speedup  old_cpu%  new_cpu%
      1        8.65        5.03      57,830      99,428     1.72x        89       151
      4        8.07        4.87      61,996     102,576     1.65x        97       163
      8        8.15        5.00      61,361      99,968     1.63x        99       175
     10        8.26        5.18      60,562      96,585     1.59x        99       184
variants: 500,000 in -> 95,957 out (404,043 rejected)
```

## Config B — 100k variants x 50k samples (heavier per-variant decode)

```
threads  old_wall_s  new_wall_s     old_v/s     new_v/s   speedup  old_cpu%  new_cpu%
      1        2.41        2.55      41,567      39,247     0.94x        69        68
      4        2.41        1.88      41,524      53,230     1.28x        72        76
      8        2.36        1.78      42,413      56,103     1.32x        75        70
     10        2.32        1.76      43,026      56,761     1.32x        77        76
variants: 100,000 in -> 19,001 out (80,999 rejected)
```

## Interpretation (honest caveats)

- The change is a **consistent wall-time win**: ~1.6-1.7x on Config A and up to
  ~1.3x on Config B. The gain comes from **overlapping decode/filter with the
  serial parquet write** (the 3-stage pipeline), reproduced on identical input.
- At single thread on the small Config B the new path is marginally **slower**
  (0.94x) — pipeline setup/handoff overhead is not amortised when the run is
  ~2.5s and the filter work is tiny.
- **These fixtures do NOT demonstrate many-core decode saturation.** CPU stayed
  well under 2 cores everywhere (old ~1 core; new peaks ~1.8 cores on the
  longer Config A). At 10k-50k samples the per-variant decode/filter is cheap
  and runs are dominated by I/O + fixed per-invocation overhead, so extra
  `--threads` barely move wall time. The wins above are pipelining overlap, not
  core scaling.
- The `~42 min / ~8.5k variants/s / 16 vCPU` figure is the **reporter's**
  environment (UKB imputed, 21.1M x 452k), not measured here. A
  fixture at that sample count (~452k) is what would exercise the parallel
  decode path; that has not been run locally.

## Reproduce

```
uv venv --python 3.12 .venv && uv pip install -e .
# then drive old vs new binaries at a thread sweep (see agents A/B driver),
# or use the single-binary sweep:
.venv/bin/python -m variant_filter_bench --threads 1,4,8,10 \
  --n-variants 500000 --n-samples 10000
```
